"""``AgentDirectory``: registration (a new epoch; the old session lost as ``replaced``, and what
it reports running ordered to unload), reports and polls for an epoch it does not hold
(``reregister``), lease expiry under a fake clock (lost once, told once), ``close``, and the
long-poll's timing."""

from __future__ import annotations

import asyncio
import time

from omnia_infer.inference.agents import ReplicaReport, ReplicaState
from omnia_infer.inference.agents.coordinator import AgentDirectory
from omnia_infer.inference.agents.messages import DeviceReport, SliceReport
from omnia_infer.inference.agents.protocol import (
    CommandPoll,
    Registration,
    Report,
    Snapshot,
)
from tests.helpers import gpu


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _registration(agent_id="nvidia-0", *running):
    devices = (DeviceReport(gpu(0), gpu(0).eligibility(True)),)
    return Registration(agent_id, "test", 1, Snapshot((SliceReport("nvidia", devices),),
                                                      tuple(running)))


def _directory(**kwargs):
    clock = Clock()
    directory = AgentDirectory(clock=clock, poll_seconds=0.05, **kwargs)
    lost = []
    directory.on_lost(lost.append)
    return directory, clock, lost


def test_register_gives_a_new_epoch_and_the_lease():
    directory, _clock, _lost = _directory()
    first = directory.register(_registration())
    second = directory.register(_registration("nvidia-1"))
    assert first.epoch >= 1 and second.epoch == first.epoch + 1
    assert (first.lease_seconds, first.heartbeat_seconds, first.poll_seconds) == (5.0, 1.0, 0.05)
    assert [s.agent_id for s in directory.sessions()] == ["nvidia-0", "nvidia-1"]


async def test_registering_again_replaces_and_unloads_what_it_reports():
    directory, _clock, lost = _directory()
    directory.register(_registration())
    old = directory.session("nvidia-0")
    running = ReplicaReport("m#1", "m", ReplicaState.READY, gpu(0), generation=4, pid=9)
    lease = directory.register(_registration("nvidia-0", running))
    assert old.lost and old.lost_reason == "replaced" and lost == ["nvidia-0"]
    batch = await directory.commands(CommandPoll("nvidia-0", lease.epoch))
    assert [(c.kind, c.unload.replica_id, c.unload.generation) for c in batch.commands] == [
        ("unload", "m#1", 4)]


async def test_a_stale_or_unknown_epoch_is_told_to_register_again():
    directory, _clock, _lost = _directory()
    lease = directory.register(_registration())
    assert directory.report(Report("nvidia-0", lease.epoch)).reregister is False
    assert directory.report(Report("nvidia-0", lease.epoch + 1)).reregister is True
    assert directory.report(Report("nobody", 1)).reregister is True
    assert (await directory.commands(CommandPoll("nobody", 1))).reregister is True


def test_a_report_renews_the_lease():
    directory, clock, lost = _directory()
    lease = directory.register(_registration())
    clock.now += 4.0
    directory.report(Report("nvidia-0", lease.epoch))
    clock.now += 4.0
    directory.expire()
    assert lost == []


def test_lease_expiry_loses_it_once_and_tells_once():
    directory, clock, lost = _directory()
    lease = directory.register(_registration())
    clock.now += 5.1
    directory.expire()
    directory.expire()
    assert lost == ["nvidia-0"] and directory.sessions() == ()
    assert directory.session("nvidia-0").lost_reason == "lease"
    assert directory.report(Report("nvidia-0", lease.epoch)).reregister is True
    assert directory.counts() == (0, 1)


async def _looks(directory, times=3):
    """Let the lease watch look ``times`` times."""
    looked = []
    expire = directory.expire
    directory.expire = lambda: (expire(), looked.append(1))
    directory.start()
    while len(looked) < times:
        await asyncio.sleep(0.005)


async def test_time_the_coordinator_itself_stood_still_counts_against_no_lease():
    """Paused for longer than a lease, it finds its agents' reports unread, not its agents
    gone: losing them would unload every model and refuse every request."""
    directory, clock, lost = _directory(heartbeat_seconds=0.04)
    lease = directory.register(_registration())
    await _looks(directory)
    clock.now += 6.0
    await asyncio.sleep(0.05)
    assert lost == []
    assert directory.report(Report("nvidia-0", lease.epoch)).reregister is False
    await directory.stop()


async def test_an_agent_gone_before_the_pause_is_still_lost_after_it():
    directory, clock, lost = _directory(heartbeat_seconds=0.04)
    directory.register(_registration())
    await _looks(directory)
    clock.now += 60.0
    await asyncio.sleep(0.05)
    assert lost == [], "the pause is not its silence"
    left = directory.session("nvidia-0").expires_at - clock.now
    assert 0 < left <= directory.lease_seconds
    clock.now += left + 0.01  # no pause: less than a heartbeat at a look would be one
    directory.expire()
    assert lost == ["nvidia-0"]
    await directory.stop()


def test_lose_is_idempotent():
    directory, _clock, lost = _directory()
    directory.register(_registration())
    directory.lose("nvidia-0", "exited")
    directory.lose("nvidia-0", "exited")
    directory.lose("nobody", "exited")
    assert lost == ["nvidia-0"]


def test_close_mutes_the_listeners_and_the_lease_watch():
    directory, clock, lost = _directory()
    directory.register(_registration())
    directory.register(_registration("nvidia-1"))
    directory.close()
    directory.lose("nvidia-0", "exited")
    assert lost == [] and directory.session("nvidia-0").lost
    clock.now += 60.0
    directory.expire()
    assert not directory.session("nvidia-1").lost, "shutting down: no lease runs out"


def test_a_listener_that_fails_stops_nothing():
    directory, _clock, lost = _directory()
    directory.on_lost(lambda agent_id: 1 / 0)
    directory.register(_registration())
    directory.lose("nvidia-0", "exited")
    assert lost == ["nvidia-0"]


def test_host_of_finds_the_live_session_holding_a_device():
    directory, _clock, _lost = _directory()
    directory.register(_registration())
    assert directory.host_of("nvidia:0").agent_id == "nvidia-0"
    assert directory.host_of("nvidia:1") is None
    directory.lose("nvidia-0", "exited")
    assert directory.host_of("nvidia:0") is None


async def test_the_long_poll_waits_then_returns_empty_and_wakes_on_a_loss():
    directory, _clock, _lost = _directory()
    lease = directory.register(_registration())
    began = time.monotonic()
    batch = await directory.commands(CommandPoll("nvidia-0", lease.epoch))
    assert batch.commands == () and not batch.reregister
    assert time.monotonic() - began >= 0.04
    directory.poll_seconds = 5.0
    waiting = asyncio.ensure_future(directory.commands(CommandPoll("nvidia-0", lease.epoch)))
    await asyncio.sleep(0.01)
    directory.lose("nvidia-0", "exited")
    assert (await asyncio.wait_for(waiting, 1.0)).reregister is True


async def test_the_watch_expires_leases_on_its_own():
    directory = AgentDirectory(lease_seconds=0.05, heartbeat_seconds=0.02)
    lost = []
    directory.on_lost(lost.append)
    directory.register(_registration())
    directory.start()
    try:
        for _ in range(100):
            if lost:
                break
            await asyncio.sleep(0.01)
    finally:
        await directory.stop()
    assert lost == ["nvidia-0"]
