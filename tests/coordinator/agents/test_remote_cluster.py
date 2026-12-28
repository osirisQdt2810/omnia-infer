"""A cluster of machines on one box (§5.6, phase 3): the coordinator in the test's loop, two
"machines" as real node agent processes over TLS, each with its own home, fake GPUs, token file
and fault proxies, replicas that are real fake-engine processes behind each node's proxy. Each
failure the design names is injected and its outcome checked."""

from __future__ import annotations

import asyncio
import os
import sys
import time

import httpx
import pytest

from tests.fakes.nodes import NodeCluster
from tests.helpers import group_alive, until

LEASE = 1.0
WAIT = 120.0

# Not on CI's macOS runner: about four times slower with processes, it has no room for these
# nine clusters in its 15 minutes (the swap test's node leg runs a node agent there); a Mac run
# by hand runs them. A test may wait out WAIT up to three times: its own ceiling is above that,
# so a failed wait reports its own assertion, not the session's 180 s timeout.
pytestmark = [
    pytest.mark.skipif(sys.platform == "darwin" and os.environ.get("CI") == "true",
                       reason="CI's macOS time budget"),
    pytest.mark.timeout(int(3 * WAIT + 60)),
]


@pytest.fixture
async def cluster(tmp_path):
    made = []

    async def make(holdings, before_start=None, **kwargs) -> NodeCluster:
        cluster = NodeCluster(tmp_path, holdings, lease=LEASE, **kwargs)
        made.append(cluster)
        if before_start is not None:
            before_start(cluster)
        await cluster.start()
        return cluster

    yield make
    for cluster in made:
        await cluster.stop()


async def test_a_model_is_placed_on_the_node_that_holds_it_and_streams_through_its_proxy(
        cluster):
    cluster = await cluster({"node-a": (), "node-b": ("x",)})
    pool = cluster.model("x", tokens=5, delay=0.02)
    assert await cluster.chat("x") == "tok0 tok1 tok2 tok3 tok4 "
    [replica] = pool.replicas
    assert replica.device.node == "node-b"
    response, streamed = await cluster.stream("x")
    chunks = [chunk async for chunk in response.aiter_raw()]
    await response.aclose()
    streamed.finish_stream()
    assert len(chunks) > 1 and b"".join(chunks).endswith(b"data: [DONE]\n\n")


async def test_max_gpus_is_a_total_over_the_nodes(cluster):
    """Two GPUs held over four: a third model takes an idle one's place, never a third GPU."""
    cluster = await cluster({"node-a": ("x", "y", "z"), "node-b": ("x", "y", "z")}, max_gpus=2)
    pools = {model_id: cluster.model(model_id, mib=20000) for model_id in ("x", "y", "z")}

    def held():
        return {w.device.id for p in pools.values() for w in p.replicas if w.running}

    await cluster.chat("x")
    await cluster.chat("y")
    assert len(held()) == 2
    await asyncio.wait_for(cluster.chat("z"), WAIT)
    assert len(held()) == 2
    assert pools["z"].running() and not (pools["x"].running() and pools["y"].running())


async def test_a_killed_node_is_replaced_elsewhere_and_loses_no_unstarted_request(cluster):
    def node_a_full(made):
        made.nodes["node-a"].list_devices(used=24000)  # nothing fits there yet

    cluster = await cluster({"node-a": ("x",), "node-b": ("x",)}, before_start=node_a_full)
    pool = cluster.model("x", delay=0.1)  # 8 tokens: 0.8 s a request
    await cluster.chat("x", max_tokens=1)
    [replica] = pool.replicas
    assert replica.device.node == "node-b"
    old = cluster.directory.session("node-b")
    engines = old.pids()
    await _free_on(cluster, "node-a")
    requests = [asyncio.ensure_future(cluster.chat("x")) for _ in range(6)]
    await until(lambda: pool.in_flight() == 2 and pool.waiting() == 4, timeout=WAIT)
    killed = time.monotonic()
    cluster.nodes["node-b"].tree.leader.kill()  # SIGKILL; TerminateProcess on Windows
    await until(lambda: replica._device is not None and replica._device.node == "node-a",
                timeout=WAIT)
    seated = time.monotonic() - killed
    after = [asyncio.ensure_future(cluster.chat("x")) for _ in range(2)]
    results = await asyncio.wait_for(asyncio.gather(*requests, *after, return_exceptions=True),
                                     WAIT)
    failures = [r for r in results if isinstance(r, BaseException)]
    assert seated < LEASE + 2.0, f"re-placed {seated:.2f}s after the kill"
    assert len(failures) <= 2, failures
    assert all(not isinstance(r, BaseException) for r in results[6:])
    cluster.spawn("node-b")
    await cluster.registered("node-b", after=old.epoch)
    if engines and sys.platform.startswith("linux"):
        # Its leftovers are swept by its next start (Linux: the ledger).
        await until(lambda: not any(group_alive(pid) for pid in engines), timeout=10)


async def test_a_control_partition_loses_the_node_its_stream_finishes_and_it_comes_back(
        cluster):
    def node_a_full(made):
        made.nodes["node-a"].list_devices(used=24000)

    cluster = await cluster({"node-a": ("x",), "node-b": ("x",)}, before_start=node_a_full)
    pool = cluster.model("x", tokens=20, delay=0.1)  # 2 s a stream, less than 3 leases
    await cluster.chat("x", max_tokens=1)
    [replica] = pool.replicas
    old = cluster.directory.session("node-b")
    engine_port = replica.port
    await _free_on(cluster, "node-a")
    response, streamed = await cluster.stream("x")
    node_b = cluster.nodes["node-b"]
    node_b.control.blackhole()
    body = b"".join([chunk async for chunk in response.aiter_raw()])
    await response.aclose()
    streamed.finish_stream()
    assert body.endswith(b"data: [DONE]\n\n"), "the data path stayed up"
    await until(lambda: old.lost, timeout=WAIT)
    assert old.lost_reason == "lease"
    await cluster.chat("x", max_tokens=1)
    assert replica.device.node == "node-a"
    # Cut off for three leases, the node unloads what it ran and keeps trying.
    await until(lambda: _free(engine_port), timeout=3 * LEASE + 10)
    assert node_b.tree.poll() is None, "a node agent never exits for a lost coordinator"
    node_b.control.heal()
    await cluster.registered("node-b", after=old.epoch)
    assert cluster.directory.session("node-b").devices("nvidia")


async def test_a_data_partition_loses_the_node_and_its_requests_are_sent_again(cluster):
    def node_a_full(made):
        made.nodes["node-a"].list_devices(used=24000)

    cluster = await cluster({"node-a": ("x",), "node-b": ("x",)}, before_start=node_a_full)
    pool = cluster.model("x")
    await cluster.chat("x", max_tokens=1)
    [replica] = pool.replicas
    assert replica.device.node == "node-b"
    await _free_on(cluster, "node-a")
    old = cluster.directory.session("node-b")
    cluster.nodes["node-b"].data.blackhole()
    cluster.nodes["node-b"].data.cut()  # no kept-alive connection outlives it
    results = await asyncio.wait_for(asyncio.gather(*(cluster.chat("x") for _ in range(3))),
                                     WAIT)
    assert all(results)
    assert old.lost and old.lost_reason == "unreachable"
    assert replica.device.node == "node-a"
    # Its control channel is up: it is told to register again, a new epoch.
    await cluster.registered("node-b", after=old.epoch)


async def test_a_caller_that_leaves_ends_the_engines_stream(cluster):
    cluster = await cluster({"node-b": ("x",)})
    pool = cluster.model("x", tokens=200, delay=0.05)
    await cluster.chat("x", max_tokens=1)
    [replica] = pool.replicas
    response, streamed = await cluster.stream("x")
    async for _chunk in response.aiter_raw():
        break
    assert await _running(replica.port) == 1
    left = time.monotonic()
    await response.aclose()
    streamed.finish_stream()
    while await _running(replica.port) != 0:
        assert time.monotonic() - left < 1.0, "the engine still generates"
        await asyncio.sleep(0.05)


async def test_a_revoked_node_exits_with_code_2_and_is_lost(cluster):
    cluster = await cluster({"node-a": (), "node-b": ()})
    node_b = cluster.nodes["node-b"]
    assert cluster.tokens.revoke("node-b")
    assert await node_b.tree.exited(within=WAIT) and node_b.tree.poll() == 2
    session = cluster.directory.session("node-b")
    await until(lambda: session.lost, timeout=WAIT)
    assert session.lost_reason == "revoked"
    assert not cluster.directory.session("node-a").lost


async def test_a_coordinator_started_again_sees_the_nodes_again_and_unloads_their_replicas(
        cluster):
    cluster = await cluster({"node-b": ("x",)})
    pool = cluster.model("x")
    await cluster.chat("x", max_tokens=1)
    [replica] = pool.replicas
    engine_port, old = replica.port, cluster.directory.session("node-b")
    await cluster.restart_coordinator()
    await cluster.registered("node-b")
    session = cluster.directory.session("node-b")
    assert session.epoch != old.epoch
    await until(lambda: _free(engine_port), timeout=WAIT)
    await until(lambda: not cluster.directory.session("node-b").running(), timeout=WAIT)


async def test_a_slow_control_channel_is_no_loss(cluster):
    """Half a lease more for every call: no loss. Its connections are opened first: a new TLS
    connection costs one more round trip, which at this latency would be a lease on its own."""
    cluster = await cluster({"node-b": ()})
    session = cluster.directory.session("node-b")
    await asyncio.sleep(LEASE)
    cluster.nodes["node-b"].control.slow(LEASE / 4)  # each way: half a lease a call
    await asyncio.sleep(3 * LEASE)
    assert not session.lost and cluster.directory.session("node-b") is session


async def _free_on(cluster: NodeCluster, name: str) -> None:
    """Free ``name``'s GPUs, and wait until the coordinator sees them free."""
    cluster.nodes[name].list_devices()
    await until(lambda: all(d.device.memory_used_mib == 0
                            for d in cluster.directory.session(name).devices("nvidia")),
                timeout=WAIT)


def _free(port: int) -> bool:
    from omnia_infer.core.process.loopback_port import LoopbackPort

    return LoopbackPort(port).is_free()


async def _running(port: int) -> int:
    """The requests a fake engine holds now (its vLLM gauge)."""
    async with httpx.AsyncClient() as client:
        text = (await client.get(f"http://127.0.0.1:{port}/metrics")).text
    line = next(x for x in text.splitlines() if x.startswith("vllm:num_requests_running"))
    return int(float(line.rsplit(" ", 1)[1]))
