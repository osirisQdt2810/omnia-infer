"""``AgentSession``: ``start`` queues a ``place``; commands stay queued until acknowledged and a
poll waits for one; events apply in order and a snapshot ends only the spawned runs it no longer
shows; ``lose`` loses every run and drops the outbox."""

from __future__ import annotations

import asyncio
import time

import pytest

from omnia_infer.coordinator.agents import AgentSession
from omnia_infer.core.contracts.agent.messages import LoadOrder, ReplicaReport, ReplicaState
from omnia_infer.core.contracts.agent.node import AgentLost
from omnia_infer.core.contracts.agent.protocol import (
    AgentEvent,
    EventKind,
    Registration,
    Report,
    Snapshot,
    UnloadCommand,
)
from tests.helpers import gpu


def _session():
    return AgentSession("nvidia-0", 3, Registration("nvidia-0"), expires_at=0.0)


def _order(replica_id="m#1", generation=1):
    return LoadOrder(replica_id, gpu(0), model="m", generation=generation, port=4100)


def _running(replica_id="m#1", generation=1, pid=50):
    return ReplicaReport(replica_id, "m", ReplicaState.READY, gpu(0), generation=generation,
                         pid=pid)


async def test_start_queues_a_place():
    session = _session()
    run = session.start(_order(), None)
    [command] = await session.take(acked=0, wait=0)
    assert command.command_id == 1 and command.kind == "place"
    assert command.place.order == _order() and run.poll() is None


async def test_commands_stay_queued_until_acknowledged():
    session = _session()
    session.start(_order(), None)
    session.send(unload=UnloadCommand("m#1", 1))
    assert [c.command_id for c in await session.take(acked=0, wait=0)] == [1, 2]
    assert [c.command_id for c in await session.take(acked=0, wait=0)] == [1, 2], "resent"
    assert [c.command_id for c in await session.take(acked=1, wait=0)] == [2]
    assert await session.take(acked=2, wait=0) == ()


async def test_a_poll_waits_and_is_woken_by_a_command():
    session = _session()
    began = time.monotonic()
    assert await session.take(acked=0, wait=0.05) == ()
    assert time.monotonic() - began >= 0.04
    waiting = asyncio.ensure_future(session.take(acked=0, wait=5.0))
    await asyncio.sleep(0.01)
    session.send(unload=UnloadCommand("m#1", 1))
    assert [c.kind for c in await asyncio.wait_for(waiting, 1.0)] == ["unload"]


async def test_events_apply_in_order_and_renew_the_lease():
    session = _session()
    run = session.start(_order(), None)
    session.apply(Report("nvidia-0", 3, (AgentEvent(EventKind.SPAWNED, "m#1", 1, pid=50),
                                         AgentEvent(EventKind.READY, "m#1", 1)),
                         Snapshot(replicas=(_running(),))), expires_at=99.0)
    assert session.expires_at == 99.0
    await run.ready()
    assert run.pid == 50 and session.pids() == (50,)


async def test_an_event_for_another_generation_is_ignored():
    session = _session()
    run = session.start(_order(generation=2), None)
    session.apply(Report(events=(AgentEvent(EventKind.STOPPED, "m#1", 1),)), expires_at=1.0)
    assert run.poll() is None


async def test_a_snapshot_ends_a_spawned_run_it_no_longer_shows_never_a_pending_one():
    session = _session()
    spawned = session.start(_order("a#1"), None)
    pending = session.start(_order("b#2"), None)
    session.apply(Report(events=(AgentEvent(EventKind.SPAWNED, "a#1", 1, pid=9),),
                         snapshot=Snapshot(replicas=(_running("a#1"),))), expires_at=1.0)
    assert spawned.poll() is None
    session.apply(Report(snapshot=Snapshot()), expires_at=2.0)
    assert spawned.poll() == 1 and pending.poll() is None
    with pytest.raises(Exception, match="exited during startup"):
        await spawned.ready()


async def test_lose_loses_every_run_and_drops_the_outbox():
    session = _session()
    run = session.start(_order(), None)
    session.apply(Report(snapshot=Snapshot(replicas=(_running(pid=77),))), expires_at=1.0)
    session.lose("lease", at=5.0)
    assert (session.lost, session.lost_reason, session.lost_at) == (True, "lease", 5.0)
    assert run.poll() == run.LOST and await session.take(acked=0, wait=1.0) == ()
    assert session.pids() == (77,), "the engines it may have left"
    assert session.send(unload=UnloadCommand("m#1", 1)) == 0
    with pytest.raises(AgentLost):
        session.start(_order("c#3"), None)


def test_devices_and_holds_read_the_last_snapshot():
    from omnia_infer.core.contracts.agent.messages import DeviceReport, SliceReport

    session = AgentSession("nvidia-1", 1, Registration("nvidia-1", snapshot=Snapshot(
        (SliceReport("nvidia", (DeviceReport(gpu(1), gpu(1).eligibility(True)),)),))),
        expires_at=0.0)
    assert [d.device.id for d in session.devices("nvidia")] == ["nvidia:1"]
    assert session.devices("cpu") == ()
    assert session.holds("nvidia:1") and not session.holds("nvidia:0")
