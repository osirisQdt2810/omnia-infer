"""``AgentRuntime`` over an in-memory link, its ``LocalAgent``'s runs with no process behind them
(``FakeHost``): one ordered stream (``SPAWNED`` before ``READY``), the
agent's own look before a start, unloads (one during a start too), duplicate commands, a new
registration when told, and the ways it stops: told to, cut off for three leases, refused. As a
node agent: it never stops when cut off, registers with its proxy, platform and holdings, takes
its data token from the lease, reads its token again after a refusal, says a taken port, and
writes its engines down. Its engines' KV events are relayed under its epoch."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from omnia_infer.agent.host import (
    AgentRuntime,
    LinkDown,
    LinkRefused,
    PlacedReplica,
    ReplicaBook,
)
from omnia_infer.agent.kv.unpacker import MsgPacker
from omnia_infer.agent.kv.zmtp import ZmtpPublisher
from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.core.contracts.agent.messages import LoadOrder, ReplicaState
from omnia_infer.core.contracts.agent.node import PortTaken
from omnia_infer.core.contracts.agent.protocol import (
    Beat,
    Command,
    CommandBatch,
    EventKind,
    Installed,
    InstalledEngine,
    Lease,
    PlaceCommand,
    ReasonCode,
    UnloadCommand,
)
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.contracts.kv.events import KvAck
from omnia_infer.core.contracts.kv.source import EngineKvEvents
from tests.fakes.runs import FakeRun
from tests.helpers import FakeRuns, fake_probe, gpu, until

LEASE = Lease(0, 0.3, 0.05, 0.05)
LAUNCH = WorkerLaunch(argv=("engine",), device_mib=1000)
FOREIGN = dataclasses.replace(gpu(1), owners_known=True, foreign_apps=1)


class Link:
    """The coordinator, in memory: it answers each call as a test sets it up."""

    def __init__(self):
        self.registrations, self.reports, self.polls, self.kv = [], [], [], []
        self.queue: list[Command] = []
        self.epoch = 0
        self.reregister = False
        self.down = False
        self.refuse = False
        self.closed = False
        self.secret = ""
        self.refused_secrets: set[str] = set()

    def authorise(self, secret):
        self.secret = secret

    def _check(self):
        if self.refuse or self.secret in self.refused_secrets:
            raise LinkRefused("401")
        if self.down:
            raise LinkDown("no answer")

    async def register(self, registration, *, timeout=None):
        self._check()
        self.epoch += 1
        self.registrations.append(registration)
        self.reregister = False
        return dataclasses.replace(LEASE, epoch=self.epoch, data_token=f"data-{self.epoch}")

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

    async def publish_kv(self, batch, *, timeout=None):
        self._check()
        self.kv.append(batch)
        return KvAck(self.reregister)

    async def aclose(self):
        self.closed = True

    def events(self):
        return [(e.kind, e.replica_id, e.generation) for r in self.reports for e in r.events]

    def failures(self):
        return [(e.reason_code, e.detail) for r in self.reports for e in r.events
                if e.kind is EventKind.FAILED]


def _runtime(monkeypatch, tmp_path, **node):
    fakes = FakeRuns(monkeypatch)
    book = ReplicaBook(PlacedReplica)
    agent = LocalAgent({"nvidia": fake_probe([gpu(0), FOREIGN])}, fakes.host,
                       processes=book.processes, agent_id="nvidia-0")
    link = Link()
    runtime = AgentRuntime(agent, book, link, agent_id="nvidia-0", version="test", **node)
    return runtime, link, book, fakes


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    return _runtime(monkeypatch, tmp_path)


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


@pytest.mark.parametrize("drain_seconds", [0.0, 5.0])
async def test_told_to_stop_as_it_registers_it_ends(monkeypatch, tmp_path, drain_seconds):
    """With something to report at that moment, too, as a drain has: its first loop is cancelled as
    what it waits for comes. Python before 3.12 swallowed such a cancellation
    (``asyncio.wait_for``), and the process never ended."""
    runtime, link, _book, _fakes = _runtime(monkeypatch, tmp_path, drain_seconds=drain_seconds)
    register = link.register

    async def told_meanwhile(registration, *, timeout=None):
        lease = await register(registration)
        runtime.stop()
        runtime._send_now.set()
        return lease

    link.register = told_meanwhile
    assert await asyncio.wait_for(runtime.run(), 5.0) == 0 and link.closed


async def test_told_to_stop_in_the_pause_after_a_lost_poll_it_ends(runtime):
    runtime, link, _book, _fakes = runtime
    task, lost = await _running(runtime), asyncio.Event()

    async def lose(poll, wait, *, timeout=None):
        lost.set()
        raise LinkDown("no answer")

    link.commands = lose
    await lost.wait()
    assert await _stop(runtime, task) == 0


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


class Ledger:
    def __init__(self):
        self.recorded, self.forgotten = [], []

    def record(self, pid):
        self.recorded.append(pid)

    def forget(self, pid):
        self.forgotten.append(pid)


HELD = Installed((InstalledEngine("vllm", ("gpu",)),), ("m",))


async def test_a_node_agent_registers_with_its_proxy_platform_and_holdings(monkeypatch,
                                                                           tmp_path):
    runtime, link, _book, _fakes = _runtime(
        monkeypatch, tmp_path, remote=True, data_url="https://gpu-b.example:8724",
        platform="linux/cuda", holdings=lambda: HELD)
    assert runtime.data_token == ""
    task = await _running(runtime)
    [registration] = link.registrations
    assert (registration.data_url, registration.platform) == ("https://gpu-b.example:8724",
                                                              "linux/cuda")
    assert registration.snapshot.installed == HELD and link.reports[-1].snapshot.installed == HELD
    assert runtime.data_token == "data-1"
    link.reregister = True
    await until(lambda: runtime.data_token == "data-2")
    await _stop(runtime, task)


async def test_a_node_agent_cut_off_unloads_everything_and_keeps_registering(monkeypatch,
                                                                             tmp_path):
    runtime, link, _book, fakes = _runtime(monkeypatch, tmp_path, remote=True)
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    link.queue.clear()
    link.down = True
    await until(lambda: runtime.orphaned and fakes.unloaded == ["m"])
    await asyncio.sleep(0.3)
    assert not task.done(), "a node agent never stops for a coordinator out of reach"
    link.down = False
    await until(lambda: len(link.registrations) == 2 and not runtime.orphaned)
    assert not any(r.running for r in link.registrations[1].snapshot.replicas)
    link.queue.append(_place(1, generation=1))
    await until(lambda: link.events().count((EventKind.READY, "m#1", 1)) == 2)
    assert await _stop(runtime, task) == 0


async def test_the_token_is_read_again_after_a_refusal(monkeypatch, tmp_path):
    tokens = iter(["old", "old", "new"])
    last = ["old"]

    def token():
        last[0] = next(tokens, last[0])
        return last[0]

    runtime, link, _book, _fakes = _runtime(monkeypatch, tmp_path, remote=True, token=token)
    link.secret = "old"
    link.refused_secrets = {"old"}
    task = await _running(runtime)
    assert link.secret == "new" and len(link.registrations) == 1
    await _stop(runtime, task)


async def test_a_refused_token_that_did_not_change_stops_it(monkeypatch, tmp_path):
    runtime, link, _book, _fakes = _runtime(monkeypatch, tmp_path, remote=True,
                                            token=lambda: "revoked")
    link.secret, link.refused_secrets = "revoked", {"revoked"}
    assert await asyncio.wait_for(runtime.run(), 5.0) == 2


async def test_a_taken_port_is_said_as_such(runtime, monkeypatch):
    runtime, link, _book, _fakes = runtime

    async def taken(order, *, launched=None):
        raise PortTaken("port 4100 is in use")

    monkeypatch.setattr(runtime._agent, "load", taken)
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: link.failures())
    assert link.failures() == [(ReasonCode.PORT_IN_USE, "port 4100 is in use")]
    await _stop(runtime, task)


async def test_its_engines_are_written_down_while_they_run(monkeypatch, tmp_path):
    ledger = Ledger()
    monkeypatch.setattr(FakeRun, "pid", 4242)
    runtime, link, book, _fakes = _runtime(monkeypatch, tmp_path, remote=True, ledger=ledger)
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    assert ledger.recorded == [4242]
    link.queue.append(_unload(2))
    await until(lambda: (EventKind.STOPPED, "m#1", 1) in link.events())
    assert ledger.forgotten == [4242] and book.process("m#1") is None
    await _stop(runtime, task)


async def test_a_rotated_token_keeps_the_session_and_its_replicas(monkeypatch, tmp_path):
    """The old token's grace ends: the refused call is made again with the new one, in the same
    epoch, and nothing is unloaded."""
    current = ["old"]
    runtime, link, _book, fakes = _runtime(monkeypatch, tmp_path, remote=True,
                                           token=lambda: current[0])
    link.secret = "old"
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    current[0] = "new"
    link.refused_secrets = {"old"}
    reports = len(link.reports)
    await until(lambda: len(link.reports) > reports + 3 and link.secret == "new")
    assert len(link.registrations) == 1 and fakes.unloaded == []
    await _stop(runtime, task)


async def test_after_a_coordinator_restart_its_generation_1_replaces_an_old_generation_2(
        monkeypatch, tmp_path):
    runtime, link, book, fakes = _runtime(monkeypatch, tmp_path, remote=True)
    task = await _running(runtime)
    link.queue.append(_place(1, generation=2))
    await until(lambda: (EventKind.READY, "m#1", 2) in link.events())
    link.queue.clear()
    link.reregister = True  # another coordinator: a new epoch, generations from 1
    await until(lambda: len(link.registrations) == 2)
    link.queue += [_unload(1, generation=2), _place(2, generation=1)]
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    assert book.generation("m#1") == 1 and book.process("m#1").running
    assert (EventKind.STOPPED, "m#1", 2) in link.events()
    await _stop(runtime, task)


async def test_a_call_refused_after_another_one_read_the_new_token_is_made_again(monkeypatch,
                                                                                  tmp_path):
    runtime, link, _book, _fakes = _runtime(monkeypatch, tmp_path, remote=True,
                                            token=lambda: "new")
    runtime._secret = "old"
    tries = []

    async def refused_once():
        tries.append(runtime._secret)
        if len(tries) == 1:
            runtime._secret = "new"  # the concurrent call read the new token meanwhile
            raise LinkRefused("401")
        return "ok"

    assert await runtime._call(refused_once) == "ok" and tries == ["old", "new"]

    async def always_refused():
        raise LinkRefused("401")

    with pytest.raises(LinkRefused):
        await runtime._call(always_refused)


async def test_a_start_replaced_by_a_new_epochs_place_starts_nothing(monkeypatch, tmp_path):
    runtime, link, book, fakes = _runtime(monkeypatch, tmp_path, remote=True)
    fakes.hold(fakes.ready, "m")
    task = await _running(runtime)
    link.queue.append(_place(1, generation=2))
    await until(lambda: (EventKind.SPAWNED, "m#1", 2) in link.events())
    link.queue.clear()
    link.reregister = True  # another coordinator, while generation 2 is still starting
    await until(lambda: len(link.registrations) == 2)
    link.queue.append(_place(1, generation=1))
    await until(lambda: (EventKind.FAILED, "m#1", 2) in link.events())
    fakes.ready["m"].set()
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    assert (EventKind.READY, "m#1", 2) not in link.events()
    assert book.generation("m#1") == 1 and book.process("m#1").running
    await _stop(runtime, task)


async def test_a_ready_runs_kv_events_are_relayed_under_its_epoch(runtime):
    from omnia_infer.core.process.loopback_port import LoopbackPort

    runtime, link, _book, _fakes = runtime
    port = LoopbackPort.any_free()
    launch = dataclasses.replace(LAUNCH, kv_events=EngineKvEvents(
        f"tcp://127.0.0.1:{port}", "vllm", "", "/tokenize"))
    link.queue.append(_place(1, launch=launch))
    task = await _running(runtime)
    publisher = ZmtpPublisher("127.0.0.1", port)
    publisher.start()
    try:
        await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
        await asyncio.wait_for(publisher.subscribed(), 5)
        await publisher.publish([b"", (0).to_bytes(8, "big"),
                                 MsgPacker.pack([0.0, [["AllBlocksCleared"]]])])
        await until(lambda: link.kv)
        [batch] = link.kv
        assert (batch.agent_id, batch.epoch) == ("nvidia-0", link.epoch)
        assert [(r.key, r.reset) for r in batch.replicas] == [("m#1/1", True)]
    finally:
        await publisher.aclose()
        await _stop(runtime, task)


async def test_a_launch_needing_more_host_ram_than_is_free_is_refused(runtime, monkeypatch):
    runtime, link, _book, _fakes = runtime
    monkeypatch.setattr(AgentRuntime, "_host_ram_free", lambda self, device: 1000)
    link.queue.append(_place(1, launch=dataclasses.replace(LAUNCH, host_mib=4096)))
    task = await _running(runtime)
    await until(lambda: link.failures())
    await _stop(runtime, task)
    [(code, detail)] = link.failures()
    assert code is ReasonCode.INSUFFICIENT_MEMORY and "4096 MiB" in detail


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


async def test_told_to_stop_it_drains_until_it_runs_nothing(monkeypatch, tmp_path):
    """1.0: its snapshots say ``draining``, a place is refused, and it exits 0 once the
    coordinator has unloaded its last replica (not before)."""
    runtime, link, _book, fakes = _runtime(monkeypatch, tmp_path, remote=True,
                                           drain_seconds=60.0, clock=Clock())
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    runtime.stop()
    await until(lambda: link.reports[-1].snapshot.draining)
    link.queue.append(_place(2, replica_id="m#2"))
    await until(lambda: link.failures())
    assert link.failures() == [(ReasonCode.START_FAILED, "agent nvidia-0 is draining")]
    for _ in range(5):
        await asyncio.sleep(0)
    assert not task.done() and len(fakes.launched) == 1
    link.queue.append(_unload(3))
    assert await asyncio.wait_for(task, 30) == 0
    assert (EventKind.STOPPED, "m#1", 1) in link.events()


async def test_a_drain_ends_at_its_deadline_and_unloads_what_is_left(monkeypatch, tmp_path):
    clock = Clock()
    runtime, link, _book, fakes = _runtime(monkeypatch, tmp_path, remote=True,
                                           drain_seconds=10.0, clock=clock)
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    runtime.stop()
    await until(lambda: link.reports[-1].snapshot.draining)
    clock.now += 9.0
    for _ in range(5):
        await asyncio.sleep(0)
    assert not task.done()
    clock.now += 2.0
    assert await asyncio.wait_for(task, 30) == 0 and fakes.unloaded == ["m"]


async def test_a_second_stop_while_draining_stops_at_once(monkeypatch, tmp_path):
    runtime, link, _book, fakes = _runtime(monkeypatch, tmp_path, remote=True,
                                           drain_seconds=60.0, clock=Clock())
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    runtime.stop()
    assert runtime.draining and not task.done()
    runtime.stop()
    assert await asyncio.wait_for(task, 30) == 0 and fakes.unloaded == ["m"]


async def test_a_registration_while_draining_says_so(monkeypatch, tmp_path):
    """A coordinator restarted during a drain hears of it at once: the node stays drained."""
    runtime, link, _book, _fakes = _runtime(monkeypatch, tmp_path, remote=True,
                                            drain_seconds=60.0, clock=Clock())
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    runtime.stop()
    link.queue.clear()
    link.reregister = True
    await until(lambda: len(link.registrations) == 2)
    assert not link.registrations[0].snapshot.draining
    assert link.registrations[1].snapshot.draining
    runtime.stop()
    await asyncio.wait_for(task, 30)


async def test_a_drain_cut_off_from_its_coordinator_stops(monkeypatch, tmp_path):
    clock = Clock()
    runtime, link, _book, fakes = _runtime(monkeypatch, tmp_path, remote=True,
                                           drain_seconds=600.0, clock=clock)
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    runtime.stop()
    link.down = True
    clock.now += LEASE.lease_seconds + 0.1
    assert await asyncio.wait_for(task, 30) == 0 and fakes.unloaded == ["m"]


async def test_with_no_drain_a_stop_is_at_once(runtime):
    runtime, link, _book, fakes = runtime
    task = await _running(runtime)
    link.queue.append(_place(1))
    await until(lambda: (EventKind.READY, "m#1", 1) in link.events())
    runtime.stop()
    assert not runtime.draining
    assert await asyncio.wait_for(task, 30) == 0 and fakes.unloaded == ["m"]
    assert not any(r.snapshot.draining for r in link.reports)
