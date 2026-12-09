"""``AgentRuntime`` over an in-memory link, its ``LocalAgent`` supervising ``Worker``s with no
process behind them (``FakeWorkers``): one ordered stream (``SPAWNED`` before ``READY``), the
agent's own look before a start, unloads (one during a start too), duplicate commands, a new
registration when told, and the ways it stops: told to, cut off for three leases, refused."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from omnia_infer.inference.agents import LoadOrder, LocalAgent, ReplicaState
from omnia_infer.inference.agents.host import AgentRuntime, LinkDown, LinkRefused, ReplicaBook
from omnia_infer.inference.agents.protocol import (
    Beat,
    Command,
    CommandBatch,
    EventKind,
    Lease,
    PlaceCommand,
    ReasonCode,
    UnloadCommand,
)
from omnia_infer.inference.engines import WorkerLaunch
from omnia_infer.inference.serving.replicas.worker import Worker
from tests.helpers import FakeWorkers, fake_probe, gpu, until

LEASE = Lease(0, 0.3, 0.05, 0.05)
LAUNCH = WorkerLaunch(argv=("engine",), device_mib=1000)
FOREIGN = dataclasses.replace(gpu(1), owners_known=True, foreign_apps=1)


class Link:
    """The coordinator, in memory: it answers each call as a test sets it up."""

    def __init__(self):
        self.registrations, self.reports, self.polls = [], [], []
        self.queue: list[Command] = []
        self.epoch = 0
        self.reregister = False
        self.down = False
        self.refuse = False
        self.closed = False

    def _check(self):
        if self.refuse:
            raise LinkRefused("401")
        if self.down:
            raise LinkDown("no answer")

    async def register(self, registration, *, timeout=None):
        self._check()
        self.epoch += 1
        self.registrations.append(registration)
        self.reregister = False
        return dataclasses.replace(LEASE, epoch=self.epoch)

    async def report(self, report, *, timeout=None):
        self._check()
        self.reports.append(report)
        return Beat(self.reregister)

    async def commands(self, poll, wait, *, timeout=None):
        self._check()
        self.polls.append(poll)
        pending = tuple(c for c in self.queue if c.command_id > poll.acked)
        if not pending:
            await asyncio.sleep(wait)
        return CommandBatch(pending, self.reregister)

    async def aclose(self):
        self.closed = True

    def events(self):
        return [(e.kind, e.replica_id, e.generation) for r in self.reports for e in r.events]

    def failures(self):
        return [(e.reason_code, e.detail) for r in self.reports for e in r.events
                if e.kind is EventKind.FAILED]


def _make(tmp_path):
    def make(order, launch):
        worker = Worker(order.model, lambda *_: launch, order.port, tmp_path)
        worker.replica_id, worker.generation = order.replica_id, order.generation - 1
        return worker

    return make


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    fakes = FakeWorkers(monkeypatch)
    book = ReplicaBook(_make(tmp_path))
    agent = LocalAgent({"nvidia": fake_probe([gpu(0), FOREIGN])}, workers=book.processes,
                       agent_id="nvidia-0")
    link = Link()
    runtime = AgentRuntime(agent, book, link, agent_id="nvidia-0", version="test")
    return runtime, link, book, fakes


def _place(command_id, replica_id="m#1", generation=1, device=None, launch=LAUNCH):
    order = LoadOrder(replica_id, device or gpu(0), model="m", generation=generation, port=4100)
    return Command(command_id, place=PlaceCommand(order, launch))


def _unload(command_id, replica_id="m#1", generation=1):
    return Command(command_id, unload=UnloadCommand(replica_id, generation, "asked"))


async def _running(runtime):
    task = asyncio.ensure_future(runtime.run())
    link = runtime._link
    await until(lambda: link.registrations and link.reports)
    return task


async def _stop(runtime, task):
    runtime.stop()
    return await asyncio.wait_for(task, 5.0)


async def test_it_registers_with_a_snapshot_of_its_devices(runtime):
    runtime, link, _book, _fakes = runtime
    task = await _running(runtime)
    [registration] = link.registrations
    assert registration.agent_id == "nvidia-0" and registration.agent_version == "test"
    [slice_report] = registration.snapshot.slices
    assert [d.device.id for d in slice_report.devices] == ["nvidia:0", "nvidia:1"]
    assert await _stop(runtime, task) == 0 and link.closed


async def test_a_place_is_spawned_then_ready_on_one_ordered_stream(runtime):
    runtime, link, book, fakes = runtime
    fakes.hold(fakes.ready, "m")
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.SPAWNED, "m#1", 1) in link.events())
    shown = [r for r in link.reports if r.snapshot.replicas]
    assert shown[-1].snapshot.replicas[0].state is ReplicaState.STARTING
    fakes.ready["m"].set()
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    assert link.events() == [(EventKind.SPAWNED, "m#1", 1), (EventKind.READY, "m#1", 1)]
    [replica] = link.reports[-1].snapshot.replicas
    assert (replica.state, replica.generation, replica.port) == (ReplicaState.READY, 1, 4100)
    assert book.process("m#1").launch_spec == LAUNCH
    await _stop(runtime, task)
    assert fakes.unloaded == ["m"], "stopping unloads everything"


@pytest.mark.parametrize("device, launch, code", [
    (FOREIGN, LAUNCH, ReasonCode.IN_USE_BY_ANOTHER_USER),
    (gpu(0), dataclasses.replace(LAUNCH, device_mib=24600), ReasonCode.INSUFFICIENT_MEMORY),
    (gpu(5), LAUNCH, ReasonCode.START_FAILED),
    (gpu(0), dataclasses.replace(LAUNCH, health_path=""), ReasonCode.INVALID_LAUNCH),
])
async def test_its_own_look_refuses_before_anything_starts(runtime, device, launch, code):
    runtime, link, _book, fakes = runtime
    task = await _running(runtime)
    link.queue.append(_place(1, device=device, launch=launch))
    await until(lambda: link.failures())
    [(reason, _detail)] = link.failures()
    assert reason is code and fakes.launched == []
    await _stop(runtime, task)


async def test_an_unload_stops_it_and_says_stopped(runtime):
    runtime, link, _book, fakes = runtime
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    link.queue.append(_unload(2))
    await until(lambda: (EventKind.STOPPED, "m#1", 1) in link.events())
    assert fakes.unloaded == ["m"]
    await _stop(runtime, task)


async def test_an_unload_during_its_start_fails_the_start_then_says_stopped(runtime):
    runtime, link, _book, fakes = runtime
    fakes.hold(fakes.ready, "m")
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.SPAWNED, "m#1", 1) in link.events())
    link.queue.append(_unload(2))
    await until(lambda: (EventKind.STOPPED, "m#1", 1) in link.events())
    assert link.events()[1:] == [(EventKind.FAILED, "m#1", 1), (EventKind.STOPPED, "m#1", 1)]
    await _stop(runtime, task)


async def test_an_unload_of_a_run_it_does_not_hold_only_says_stopped(runtime):
    runtime, link, _book, fakes = runtime
    task = await _running(runtime)
    link.queue.append(_unload(1, "nobody#9", 3))
    await until(lambda: (EventKind.STOPPED, "nobody#9", 3) in link.events())
    assert fakes.unloaded == []
    await _stop(runtime, task)


async def test_a_duplicate_command_or_generation_is_done_once(runtime):
    runtime, link, _book, fakes = runtime
    task = await _running(runtime)
    link.queue += [_place(1), _place(2)]
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    await until(lambda: link.polls[-1].acked == 2)
    await asyncio.sleep(0.1)
    assert fakes.launched == [("m", "nvidia:0", 0.0)]
    assert link.events() == [(EventKind.SPAWNED, "m#1", 1), (EventKind.READY, "m#1", 1)]
    await _stop(runtime, task)


async def test_told_to_register_again_it_does_with_what_it_runs(runtime):
    runtime, link, _book, _fakes = runtime
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    link.queue.clear()
    link.reregister = True
    await until(lambda: len(link.registrations) == 2)
    [replica] = link.registrations[1].snapshot.replicas
    assert (replica.replica_id, replica.generation, replica.running) == ("m#1", 1, True)
    await until(lambda: link.polls[-1].epoch == 2)
    assert link.polls[-1].acked == 0, "command ids start over with the new epoch"
    await _stop(runtime, task)


async def test_cut_off_for_three_leases_it_unloads_everything_and_stops(runtime):
    runtime, link, _book, fakes = runtime
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    link.down = True
    code = await asyncio.wait_for(task, 5.0)
    assert code == 0 and runtime.orphaned and fakes.unloaded == ["m"]


async def test_never_reaching_the_coordinator_it_stops_after_three_leases(runtime, monkeypatch):
    runtime, link, _book, _fakes = runtime
    monkeypatch.setattr(AgentRuntime, "first_lease_seconds", 0.1)
    runtime._lease = dataclasses.replace(LEASE, lease_seconds=0.1)
    link.down = True
    assert await asyncio.wait_for(runtime.run(), 5.0) == 0 and runtime.orphaned


async def test_refused_it_stops_with_code_2(runtime):
    runtime, link, _book, _fakes = runtime
    link.refuse = True
    assert await asyncio.wait_for(runtime.run(), 5.0) == 2 and link.closed


async def test_a_command_of_an_unknown_kind_is_skipped(runtime):
    runtime, link, _book, _fakes = runtime
    task = await _running(runtime)
    link.queue += [Command(1), _place(2)]
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    await _stop(runtime, task)
