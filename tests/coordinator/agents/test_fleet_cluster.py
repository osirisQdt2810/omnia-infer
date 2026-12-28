"""A cluster on one box (§5.6): three fake GPUs, an agent process each and one for the CPU, the
coordinator in the test's loop, replicas that are real fake-engine processes. Each failure the
design names is injected and its outcome checked: a killed agent, a paused one, a cut control
channel, a slow one that must not be lost, and a coordinator that is gone."""

from __future__ import annotations

import asyncio
import os
import signal
import time

import pytest

from omnia_infer.core.process.loopback_port import LoopbackPort
from tests.fakes.cluster import FakeCluster
from tests.fakes.fault_proxy import FaultProxy
from tests.helpers import posix_only, until

LEASE = 1.0
#: Long enough to finish whatever a scenario starts on a slow runner, short enough to fail.
WAIT = 120.0
#: A test may wait out WAIT up to three times: its own ceiling is above that, so a failed wait
#: reports its own assertion, not the session's 180 s timeout.
pytestmark = pytest.mark.timeout(int(3 * WAIT + 60))


@pytest.fixture
async def cluster(tmp_path):
    """Makes a cluster (``before_start(cluster)`` runs first) and stops it after the test."""
    clusters = []

    async def make(before_start=None, **kwargs) -> FakeCluster:
        made = FakeCluster(tmp_path, lease=LEASE, **kwargs)
        clusters.append(made)
        if before_start is not None:
            await before_start(made)
        await made.start()
        return made

    yield make
    for made in clusters:
        await made.stop()


async def _placed(cluster: FakeCluster, pool, **chat) -> tuple:
    """The model running, and the agent (and its session) holding its one replica."""
    await cluster.chat(pool.model_id, **chat)
    [replica] = pool.replicas
    agent_id = cluster.agent_of(replica.device.id)
    return replica, agent_id, cluster.directory.session(agent_id)


async def test_a_killed_agent_is_replaced_within_a_lease_and_loses_no_unstarted_request(
        cluster):
    cluster = await cluster()
    pool = cluster.model("m", delay=0.25)  # 8 tokens: 2 s a request
    replica, victim, session = await _placed(cluster, pool, max_tokens=1)
    old_port, old_device = replica.port, replica.device.id
    requests = [asyncio.ensure_future(cluster.chat("m")) for _ in range(6)]
    await until(lambda: pool.in_flight() == 2 and pool.waiting() == 4, timeout=WAIT)
    killed = time.monotonic()
    cluster.tree(victim).leader.kill()  # SIGKILL on POSIX, TerminateProcess on Windows
    await until(lambda: replica._device is not None and replica._device.id != old_device,
                timeout=WAIT)
    seated = time.monotonic() - killed
    after = [asyncio.ensure_future(cluster.chat("m")) for _ in range(2)]
    results = await asyncio.wait_for(asyncio.gather(*requests, *after, return_exceptions=True),
                                     WAIT)
    failures = [r for r in results if isinstance(r, BaseException)]
    assert seated < LEASE, f"re-placed {seated:.2f}s after the kill"
    assert len(failures) <= 2, failures
    assert all(not isinstance(r, BaseException) for r in results[6:])
    await until(lambda: LoopbackPort(old_port).is_free(), timeout=10)
    await until(lambda: (s := cluster.directory.session(victim)) is not None and not s.lost
                and s.epoch > session.epoch, timeout=WAIT)


@posix_only
async def test_a_paused_agent_is_lost_and_replaced_its_requests_in_flight_finish(cluster):
    """Paused (the slow-node case): lost after a lease and its replica placed elsewhere, while
    the engine it runs still answers what it holds (the data path is direct). Resumed, it is
    told to unload what it ran (v1 adopts nothing) and its GPU comes back."""
    cluster = await cluster()
    pool = cluster.model("m", delay=0.3)
    replica, victim, session = await _placed(cluster, pool, max_tokens=1)
    old_port, old_device = replica.port, replica.device.id
    pid = cluster.tree(victim).pid
    in_flight = asyncio.ensure_future(cluster.chat("m"))  # 8 tokens: 2.4 s
    await until(lambda: pool.in_flight() == 1, timeout=WAIT)
    os.kill(pid, signal.SIGSTOP)
    try:
        await until(lambda: session.lost, timeout=WAIT)
        assert session.lost_reason == "lease" and not in_flight.done()
        await until(lambda: replica._device is not None and replica._device.id != old_device,
                    timeout=WAIT)
        assert old_device not in {d.device.id for d in
                                  cluster.manager.agent.inventory("nvidia").devices}
        assert await asyncio.wait_for(in_flight, WAIT), "the paused agent's engine finished it"
    finally:
        os.kill(pid, signal.SIGCONT)
    await until(lambda: (s := cluster.directory.session(victim)) is not None and not s.lost
                and s.epoch > session.epoch, timeout=WAIT)
    await until(lambda: LoopbackPort(old_port).is_free(), timeout=WAIT)
    await until(lambda: old_device in {d.device.id for d in
                                       cluster.manager.agent.inventory("nvidia").devices},
                timeout=WAIT)
    assert await cluster.chat("m")


@posix_only
async def test_an_agent_paused_past_three_leases_is_fenced_and_restarted(cluster):
    cluster = await cluster()
    pool = cluster.model("m")
    replica, victim, session = await _placed(cluster, pool)
    old_port, old_pid = replica.port, replica.pid
    tree = cluster.tree(victim)
    os.kill(tree.pid, signal.SIGSTOP)
    await until(lambda: tree.poll() is not None, timeout=WAIT)
    await until(lambda: LoopbackPort(old_port).is_free(), timeout=10)
    await until(lambda: (s := cluster.directory.session(victim)) is not None and not s.lost
                and s.epoch > session.epoch, timeout=WAIT)
    assert old_pid and await cluster.chat("m")


@pytest.mark.parametrize("slow", [False, True], ids=["partition", "no-false-loss"])
async def test_the_control_channel_cut_or_slow(cluster, slow):
    """Cut: lost and replaced, its GPU out of the inventory for the whole loss; healed, it
    registers again and its replica is unloaded. Slow (half a lease more for every call): never
    lost. The data path is never touched."""
    proxy = FaultProxy(0)

    async def in_front(made):
        proxy.upstream_port = made.coordinator.port
        await proxy.start()
        made.control_urls["nvidia-2"] = proxy.url

    try:
        cluster = await cluster(before_start=in_front)
        pool = cluster.model("m")
        replica, victim, session = await _placed(cluster, pool)
        assert victim == "nvidia-2", "the highest free index is taken first"
        if slow:
            proxy.slow(LEASE / 4)  # each way
            await asyncio.sleep(4 * LEASE)
            assert not session.lost and await cluster.chat("m")
            return
        old_port, old_device = replica.port, replica.device.id
        proxy.blackhole()
        await until(lambda: session.lost, timeout=WAIT)
        await until(lambda: replica._device is not None and replica._device.id != old_device,
                    timeout=WAIT)
        seen = []
        for _ in range(10):
            seen.append(old_device in {d.device.id for d in
                                       cluster.manager.agent.inventory("nvidia").devices})
            await asyncio.sleep(0.1)
        assert not any(seen), "a GPU whose agent is lost is never offered"
        assert await cluster.chat("m")
        proxy.heal()
        await until(lambda: (s := cluster.directory.session(victim)) is not None
                    and not s.lost and s.epoch > session.epoch, timeout=WAIT)
        await until(lambda: LoopbackPort(old_port).is_free(), timeout=WAIT)
    finally:
        proxy.heal()
        await proxy.stop()


@posix_only
async def test_with_the_coordinator_gone_the_agents_unload_and_exit(cluster):
    cluster = await cluster()
    pool = cluster.model("m")
    replica, victim, _session = await _placed(cluster, pool)
    old_port = replica.port
    watch = cluster.fleet._watch
    watch.cancel()  # nobody restarts them: the coordinator is gone
    trees = [m.tree for m in cluster.fleet._members]
    await cluster.coordinator.stop_listening()
    began = time.monotonic()
    await until(lambda: all(t.poll() is not None for t in trees), timeout=WAIT)
    assert time.monotonic() - began < 3 * LEASE + 5
    assert [t.poll() for t in trees] == [0] * len(trees)
    await until(lambda: LoopbackPort(old_port).is_free(), timeout=10)
