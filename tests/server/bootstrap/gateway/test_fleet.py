"""``GatewayWorkers``: N workers spawned with the secret and the log format in their environment
(never in argv) and the listening socket's descriptor alone; an exit forgotten at once and
started again after a backoff that doubles and resets once the worker is ready; a silent worker
fenced; a drain told and waited for, a kill when a second signal comes; a recycle (ids that
alternate, each replacement ready before the old worker drains, an abort when one never is) and
the Windows rule (any exit rebinds the socket and replaces every worker, once; a recycle is a
rebind). Processes are
stand-ins on a fake clock here; the cluster and chaos tests run real ones."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.core.home.tables import LOG_FORMAT_ENV
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.server.bootstrap.commands.node.gateway import SECRET_ENV
from omnia_infer.server.bootstrap.gateway.fleet import GatewayWorkers
from omnia_infer.server.services.metrics import GatewayProcessMetrics

SECRET = "s3cret-for-this-run"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeTree:
    launched: list["FakeTree"] = []

    def __init__(self, argv, env, pass_fds) -> None:
        self.argv, self.env, self.pass_fds = argv, env, pass_fds
        self.pid = 100 + len(FakeTree.launched)
        self.code = None
        self.killed = False
        self.reaped = False

    @classmethod
    def launch(cls, argv, *, env, stdout, stderr, pass_fds=()):
        tree = cls(argv, env, pass_fds)
        cls.launched.append(tree)
        return tree

    def poll(self):
        return self.code

    def kill(self):
        self.killed = True
        self.code = -9

    async def gone(self, within):
        self.reaped = True
        return True


class Channel:
    """The supervisor's channel, as the fleet reads and tells it."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.pongs: dict[str, float] = {}
        self.ready_ids: set[str] = set()
        self.forgotten: list[str] = []
        self.drained = 0
        self.told: list[str] = []
        #: Workers whose stream still has frames to read (no Bye yet).
        self.unsettled: set[str] = set()

    def connected(self):
        return dict(self.pongs)

    def ready(self):
        return set(self.ready_ids)

    def forget(self, worker_id):
        self.forgotten.append(worker_id)
        self.pongs.pop(worker_id, None)
        self.ready_ids.discard(worker_id)

    def settled(self, worker_id):
        return worker_id not in self.unsettled

    def drain_all(self):
        self.drained += 1

    def drain(self, worker_id):
        self.told.append(worker_id)

    def hello(self, worker_id, ready=True):
        self.pongs[worker_id] = self.clock()
        if ready:
            self.ready_ids.add(worker_id)


class Listener:
    def __init__(self, fd: int = 17, fail: bool = False) -> None:
        self.fd, self.fail, self.closed = fd, fail, False

    def inherit_fd(self):
        return self.fd

    async def renew(self, *, within):
        self.closed = True
        if self.fail:
            raise OSError("the port is taken")
        return Listener(self.fd + 1)


@pytest.fixture(autouse=True)
def _fresh_trees():
    FakeTree.launched = []


async def _end(fleet: GatewayWorkers) -> None:
    fleet.kill()
    await fleet.drain()


def _fleet(count: int = 2, *, rebind_on_exit: bool = False, listener=None):
    clock = Clock()
    channel = Channel(clock)
    metrics = GatewayProcessMetrics(MetricRegistry(), "supervisor", supervisor=True)
    fleet = GatewayWorkers(count, lambda spec: ["gateway", "--worker-id", spec.worker_id],
                           channel, listener or Listener(), secret=SECRET, log_format="json",
                           metrics=metrics, process_tree=FakeTree, clock=clock,
                           rebind_on_exit=rebind_on_exit)
    return fleet, channel, clock, metrics


async def test_each_worker_gets_its_id_the_secret_and_the_socket_alone():
    fleet, _channel, _clock, _metrics = _fleet(3)
    await fleet.start()
    try:
        assert [t.argv[-1] for t in FakeTree.launched] == ["gw-0", "gw-1", "gw-2"]
        for tree in FakeTree.launched:
            assert tree.env[SECRET_ENV] == SECRET and tree.env[LOG_FORMAT_ENV] == "json"
            assert SECRET not in tree.argv and tree.pass_fds == (17,)
        assert fleet.pid_of("gw-1") == FakeTree.launched[1].pid and fleet.pid_of("x") == 0
        assert fleet.counts() == {"ready": 0, "starting": 3, "draining": 0}
    finally:
        await _end(fleet)


async def test_an_exit_is_forgotten_and_started_again_after_a_doubling_backoff():
    fleet, channel, clock, metrics = _fleet(1)
    await fleet.start()
    first = FakeTree.launched[0]
    first.code = 1
    fleet.check()
    assert channel.forgotten == ["gw-0"] and len(FakeTree.launched) == 1
    clock.now += GatewayWorkers.restart_seconds
    fleet.check()
    second = FakeTree.launched[1]
    second.code = 1  # exits again before it was ever ready: the wait doubles
    fleet.check()
    clock.now += GatewayWorkers.restart_seconds
    fleet.check()
    assert len(FakeTree.launched) == 2
    clock.now += GatewayWorkers.restart_seconds
    fleet.check()
    assert len(FakeTree.launched) == 3
    channel.hello("gw-0")  # ready: its failures are over
    fleet.check()
    FakeTree.launched[2].code = 1
    fleet.check()
    clock.now += GatewayWorkers.restart_seconds
    fleet.check()
    assert len(FakeTree.launched) == 4
    assert metrics._restarts.samples() == [({"reason": "exited"}, 3.0)]
    await _end(fleet)


async def test_an_exited_worker_is_reaped_at_once_not_at_shutdown():
    """Review: on Windows an exited tree keeps a job handle until ``gone()``: reaped as it
    exits, restarts never pile them up."""
    fleet, _channel, _clock, _metrics = _fleet(1)
    await fleet.start()
    first = FakeTree.launched[0]
    first.code = 1
    fleet.check()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert first.reaped and not fleet._reaping
    await _end(fleet)


async def test_a_worker_silent_too_long_is_fenced_and_started_again():
    fleet, channel, clock, metrics = _fleet(1)
    await fleet.start()
    channel.hello("gw-0")
    clock.now += GatewayWorkers.fence_seconds - 1
    fleet.check()
    assert not FakeTree.launched[0].killed
    clock.now += 2
    fleet.check()
    assert FakeTree.launched[0].killed and channel.forgotten == ["gw-0"]
    fleet.check()  # its exit is seen: a fence, not a crash
    clock.now += GatewayWorkers.restart_seconds
    fleet.check()
    assert len(FakeTree.launched) == 2
    assert metrics._restarts.samples() == [({"reason": "fenced"}, 1.0)]
    await _end(fleet)


async def test_a_worker_that_never_connects_is_fenced():
    fleet, _channel, clock, _metrics = _fleet(1)
    await fleet.start()
    clock.now += GatewayWorkers.connect_seconds + 1
    fleet.check()
    assert FakeTree.launched[0].killed
    await _end(fleet)


async def test_a_drain_is_told_and_waited_for_and_nothing_starts_again():
    fleet, channel, clock, _metrics = _fleet(2)
    await fleet.start()
    for tree in FakeTree.launched:
        channel.hello(tree.argv[-1])
    assert fleet.counts() == {"ready": 2, "starting": 0, "draining": 0}
    fleet.begin_drain()
    fleet.begin_drain()
    assert channel.drained == 1 and fleet.counts()["draining"] == 2
    for tree in FakeTree.launched:
        tree.code = 0
    await fleet.drain()
    clock.now += 100
    fleet.check()
    assert len(FakeTree.launched) == 2 and fleet.counts()["draining"] == 0


async def test_kill_ends_every_worker_at_once():
    fleet, _channel, _clock, _metrics = _fleet(2)
    await fleet.start()
    fleet.kill()
    assert all(tree.killed for tree in FakeTree.launched)
    await fleet.drain()


def _ids(trees) -> list[str]:
    return [tree.argv[-1] for tree in trees]


async def _turns(n: int = 3) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


async def _ready_when_started(fleet, channel, worker_id):
    """Wait (loop turns) until ``worker_id`` is started, then say it is ready."""
    while worker_id not in _ids(FakeTree.launched):
        await asyncio.sleep(0)
    channel.hello(worker_id)


def test_ids_alternate_within_their_slot():
    from omnia_infer.server.bootstrap.gateway.fleet import GatewayWorkerSpec

    assert GatewayWorkerSpec("gw-1").alternate(3).worker_id == "gw-4"
    assert GatewayWorkerSpec("gw-4").alternate(3).worker_id == "gw-1"
    assert GatewayWorkerSpec("gw-0").alternate(1).worker_id == "gw-1"


async def test_a_recycle_starts_each_replacement_and_drains_the_old_one_once_it_is_ready(
        monkeypatch):
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, _clock, metrics = _fleet(2)
    await fleet.start()
    for worker_id in ("gw-0", "gw-1"):
        channel.hello(worker_id)
    task = fleet.begin_recycle()
    await _turns()
    assert _ids(FakeTree.launched) == ["gw-0", "gw-1", "gw-2"] and channel.told == []
    with pytest.raises(RuntimeError, match="busy"):
        fleet.begin_recycle()
    channel.hello("gw-2")  # ready: only now is gw-0 told to drain
    await _ready_when_started(fleet, channel, "gw-3")
    assert await task == 2
    assert channel.told == ["gw-0", "gw-1"] and [s.worker_id for s in fleet.specs] == \
        ["gw-2", "gw-3"]
    assert fleet.counts() == {"ready": 2, "starting": 0, "draining": 2} and fleet.recycling
    FakeTree.launched[0].code = FakeTree.launched[1].code = 0
    fleet.check()  # the old ones exit: forgotten, never started again
    assert channel.forgotten == ["gw-0", "gw-1"] and not fleet.recycling
    assert fleet.counts() == {"ready": 2, "starting": 0, "draining": 0}
    assert metrics._restarts.samples() == [({"reason": "recycled"}, 2.0)]
    fleet.begin_recycle()  # a second recycle is allowed now (the drain below stops it)
    await _end(fleet)


async def test_a_retired_worker_whose_last_frames_are_unread_is_left_to_its_stream(
        monkeypatch):
    """Review: its process reaped before the channel read its final metrics; the stream's close
    forgets it then, not the watch now."""
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, _clock, _metrics = _fleet(1)
    await fleet.start()
    channel.hello("gw-0")
    task = fleet.begin_recycle()
    await _ready_when_started(fleet, channel, "gw-1")
    assert await task == 1
    channel.unsettled.add("gw-0")
    FakeTree.launched[0].code = 0
    fleet.check()
    assert channel.forgotten == [] and not fleet.recycling
    await _end(fleet)


async def test_a_roll_waits_for_a_worker_still_draining_under_the_id_it_reuses(monkeypatch):
    """Review: a second recycle is refused while a first one's workers drain; and a roll,
    however started, starts no replacement under an id whose old worker still runs (its Ready
    and its cleanup would be taken for the new one's)."""
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, _clock, _metrics = _fleet(1)
    await fleet.start()
    channel.hello("gw-0")
    first = fleet.begin_recycle()
    await _ready_when_started(fleet, channel, "gw-1")
    assert await first == 1  # gw-0 drains now
    with pytest.raises(RuntimeError, match="busy"):
        fleet.begin_recycle()
    second = asyncio.ensure_future(fleet._roll())  # back to gw-0, which still runs
    await _turns(5)
    assert _ids(FakeTree.launched) == ["gw-0", "gw-1"]
    FakeTree.launched[0].code = 0
    fleet.check()  # gw-0 exits: reaped and forgotten
    await _ready_when_started(fleet, channel, "gw-0")
    assert await second == 1 and _ids(FakeTree.launched) == ["gw-0", "gw-1", "gw-0"]
    await _end(fleet)


async def test_a_replacement_never_ready_aborts_the_recycle_and_keeps_the_old_worker(
        monkeypatch):
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, clock, metrics = _fleet(2)
    await fleet.start()
    for worker_id in ("gw-0", "gw-1"):
        channel.hello(worker_id)
    task = fleet.begin_recycle()
    await _turns()
    clock.now += GatewayWorkers.ready_seconds + 1
    for worker_id in ("gw-0", "gw-1"):
        channel.hello(worker_id)  # still answering pings
    assert await task == 0
    replacement = FakeTree.launched[2]
    assert replacement.killed and channel.told == []
    assert [s.worker_id for s in fleet.specs] == ["gw-0", "gw-1"]
    assert metrics._restarts.samples() == []
    await _end(fleet)


async def test_a_replacement_that_exits_aborts_too(monkeypatch):
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, _clock, _metrics = _fleet(1)
    await fleet.start()
    channel.hello("gw-0")
    task = fleet.begin_recycle()
    await _turns()
    FakeTree.launched[1].code = 1
    assert await task == 0 and [s.worker_id for s in fleet.specs] == ["gw-0"]
    await _end(fleet)


async def test_a_drain_during_a_recycle_stops_it_and_waits_for_every_worker(monkeypatch):
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, _clock, _metrics = _fleet(1)
    await fleet.start()
    channel.hello("gw-0")
    fleet.begin_recycle()
    await _turns()
    FakeTree.launched[0].code = 0
    for tree in FakeTree.launched[1:]:
        tree.code = 0
    await fleet.drain()
    assert FakeTree.launched[1].killed  # the replacement never taken
    with pytest.raises(RuntimeError, match="busy"):
        fleet.begin_recycle()


async def test_on_windows_any_exit_rebinds_once_and_replaces_every_worker(monkeypatch):
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    first_socket = Listener()
    fleet, channel, _clock, metrics = _fleet(3, rebind_on_exit=True, listener=first_socket)
    await fleet.start()
    for worker_id in ("gw-0", "gw-1", "gw-2"):
        channel.hello(worker_id)
    fleet.check()  # each said Ready: a crash of one rebinds at once
    FakeTree.launched[1].code = 1  # a crash
    fleet.check()
    FakeTree.launched[2].code = 1  # another, while the rebind runs: ignored
    fleet.check()
    await _turns(5)
    assert first_socket.closed and fleet.listener is not first_socket
    assert _ids(FakeTree.launched[3:]) == ["gw-3", "gw-4", "gw-5"]
    assert all(tree.pass_fds == (18,) for tree in FakeTree.launched[3:])  # the new socket
    assert channel.told == ["gw-0"]  # the one still alive drains
    assert metrics._restarts.samples() == [({"reason": "rebound"}, 3.0)]
    FakeTree.launched[0].code = 0
    fleet.check()
    assert len(FakeTree.launched) == 6  # old workers are never started again
    await _end(fleet)


async def test_a_rebind_that_cannot_bind_again_reports_the_lost_socket(monkeypatch):
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, _clock, _metrics = _fleet(2, rebind_on_exit=True,
                                              listener=Listener(fail=True))
    lost: list[BaseException] = []
    fleet.on_socket_lost = lost.append
    await fleet.start()
    FakeTree.launched[0].code = 4
    fleet.check()
    await _turns(5)
    assert len(lost) == 1 and isinstance(lost[0], OSError)
    assert len(FakeTree.launched) == 2  # nothing started on no socket
    await _end(fleet)


async def test_posix_keeps_one_restart_per_exit():
    fleet, _channel, clock, _metrics = _fleet(2, rebind_on_exit=False)
    await fleet.start()
    FakeTree.launched[0].code = 4  # its listener lost: on POSIX the descriptor is still good
    fleet.check()
    clock.now += GatewayWorkers.restart_seconds
    fleet.check()
    assert _ids(FakeTree.launched) == ["gw-0", "gw-1", "gw-0"]
    await _end(fleet)


async def test_on_windows_a_worker_that_never_starts_backs_off_between_rebinds(monkeypatch):
    """A worker that exits before it is ever ready rebinds only after its backoff, which
    doubles for the next ones: never a bind-and-spawn loop."""
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, _channel, _clock, _metrics = _fleet(1, rebind_on_exit=True)
    slept: list[float] = []
    real_sleep = asyncio.sleep

    async def sleep(seconds, *args):
        if seconds > 0:
            slept.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    await fleet.start()
    FakeTree.launched[0].code = 4  # loses its listener at once, never ready
    fleet.check()
    await _turns(5)
    assert slept[:1] == [GatewayWorkers.restart_seconds]
    assert fleet._members[0].backoff == 2 * GatewayWorkers.restart_seconds
    await _end(fleet)


async def test_on_windows_a_recycle_is_a_rebind(monkeypatch):
    """There the old acceptor's drain would leave the socket to nobody (only the first worker
    that accepts holds it): the recycle replaces every worker at once on a new socket."""
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    first_socket = Listener()
    fleet, channel, _clock, metrics = _fleet(2, rebind_on_exit=True, listener=first_socket)
    await fleet.start()
    for worker_id in ("gw-0", "gw-1"):
        channel.hello(worker_id)
    assert await fleet.recycle() == 2
    assert first_socket.closed and channel.told == ["gw-0", "gw-1"]
    assert _ids(FakeTree.launched[2:]) == ["gw-2", "gw-3"]
    assert metrics._restarts.samples() == [({"reason": "rebound"}, 2.0)]
    await _end(fleet)


async def test_a_replacement_that_cannot_launch_stops_the_recycle_not_the_server(monkeypatch):
    """Review: a launch error is not a lost socket: the workers stay, nothing exits 3."""
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, _clock, _metrics = _fleet(1)
    lost: list[BaseException] = []
    fleet.on_socket_lost = lost.append
    await fleet.start()
    channel.hello("gw-0")
    monkeypatch.setattr(FakeTree, "launch", classmethod(
        lambda cls, *a, **k: (_ for _ in ()).throw(OSError("no such file"))))
    with pytest.raises(OSError):
        await fleet.recycle()
    assert lost == [] and [s.worker_id for s in fleet.specs] == ["gw-0"]
    assert not FakeTree.launched[0].killed and channel.told == []
    await _end(fleet)


async def test_a_second_rebind_waits_for_a_worker_still_draining_under_the_id_it_needs(
        monkeypatch):
    """Review: a worker told to drain by the first rebind, still answering a long stream, keeps
    its id: the second rebind's replacement under that id starts once it is gone, not by
    killing it."""
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, _clock, _metrics = _fleet(1, rebind_on_exit=True)
    await fleet.start()
    channel.hello("gw-0")
    fleet.check()
    assert await fleet.recycle(rebind=True) == 1  # gw-0 drains a long stream, gw-1 serves
    channel.hello("gw-1")
    fleet.check()
    gw0, gw1 = FakeTree.launched
    gw1.code = 4  # gw-1 loses its listener: a rebind wants the id gw-0, which still drains
    fleet.check()
    await _turns(5)
    assert not gw0.killed and len(FakeTree.launched) == 2
    gw0.code = 0  # its stream ended
    fleet.check()
    fleet.check()
    assert _ids(FakeTree.launched) == ["gw-0", "gw-1", "gw-0"] and not gw0.killed
    await _end(fleet)


async def test_a_launch_that_fails_after_a_rebind_is_tried_again_by_the_watch(monkeypatch):
    """Review: the old workers drain already, so a replacement that cannot launch is retried
    after its backoff (never left unstarted, never ending the watch)."""
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, clock, _metrics = _fleet(1, rebind_on_exit=True)
    await fleet.start()
    channel.hello("gw-0")
    fleet.check()
    real = FakeTree.launch.__func__
    failing = [True]

    def launch(cls, *args, **kwargs):
        if failing[0]:
            raise OSError("the executable is gone")
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(FakeTree, "launch", classmethod(launch))
    FakeTree.launched[0].code = 4
    fleet.check()
    await _turns(5)
    assert len(FakeTree.launched) == 1 and fleet._members[0].restart_at is not None
    clock.now += GatewayWorkers.restart_seconds
    fleet.check()  # still failing: tried again later, the watch goes on
    assert fleet._members[0].tree is None
    failing[0] = False
    clock.now += 2 * GatewayWorkers.restart_seconds
    fleet.check()
    assert _ids(FakeTree.launched) == ["gw-0", "gw-1"]
    await _end(fleet)


async def test_a_worker_still_starting_is_not_fenced_for_its_pings(monkeypatch):
    """A worker connected but not yet ready (building its app, which a slow machine spends
    seconds of its loop on) has the connect window, not the ping one."""
    fleet, channel, clock, _metrics = _fleet(1)
    await fleet.start()
    channel.hello("gw-0", ready=False)
    clock.now += GatewayWorkers.fence_seconds + 1
    fleet.check()
    assert not FakeTree.launched[0].killed
    clock.now += GatewayWorkers.connect_seconds
    fleet.check()
    assert FakeTree.launched[0].killed
    await _end(fleet)


async def test_a_replacement_that_said_ready_then_exited_is_not_handed_over_to(monkeypatch):
    """Review: the channel may still hold the Ready of a replacement that has exited: the
    recycle looks at the process first, and keeps the worker it would have replaced."""
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, _clock, _metrics = _fleet(1)
    await fleet.start()
    channel.hello("gw-0")
    task = fleet.begin_recycle()
    await _turns()
    channel.hello("gw-1")  # Ready, then gone before the recycle looked
    FakeTree.launched[1].code = 1
    assert await task == 0 and channel.told == []
    assert [s.worker_id for s in fleet.specs] == ["gw-0"]
    await _end(fleet)


async def test_a_stall_of_the_supervisor_itself_fences_nobody(monkeypatch):
    """Its own look came late (its loop stalled, as on a starved runner): the pongs it has not
    read are no worker's fault, so the silence counts from when it resumed."""
    fleet, channel, clock, _metrics = _fleet(2)
    await fleet.start()
    for worker_id in ("gw-0", "gw-1"):
        channel.hello(worker_id)
    fleet.check()
    clock.now += GatewayWorkers.fence_seconds * 2  # stalled
    fleet.check()
    clock.now += 1.0
    fleet.check()
    assert not any(tree.killed for tree in FakeTree.launched)
    for _ in range(int(GatewayWorkers.fence_seconds / 0.25) + 1):  # ticking, still silent
        clock.now += 0.25
        fleet.check()
    assert all(tree.killed for tree in FakeTree.launched)
    await _end(fleet)


async def test_a_staged_and_an_installed_lost_listener_renew_the_socket_once(monkeypatch):
    """Review: the watch's rebind for a worker's exit, then a second request a moment later (a
    second exit), go through one owner: one renewal."""
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    renewals: list[int] = []

    started, release = asyncio.Event(), asyncio.Event()

    class Counted(Listener):
        async def renew(self, *, within):
            renewals.append(1)
            started.set()
            await release.wait()  # held open: the second request meets a renewal under way
            return await super().renew(within=within)

    fleet, channel, _clock, _metrics = _fleet(2, rebind_on_exit=True, listener=Counted())
    await fleet.start()
    for worker_id in ("gw-0", "gw-1"):
        channel.hello(worker_id)
    fleet.check()
    member = fleet._members[1]
    member.tree.code = 4
    fleet.check()  # the watch: gw-1 lost its listener, a rebind begins
    await asyncio.wait_for(started.wait(), 1.0)
    rebind = fleet._recycling
    fleet._request_rebind()  # a second request, while the renewal runs
    assert fleet._recycling is rebind and not rebind.cancelled()
    release.set()
    await _turns(8)
    assert len(renewals) == 1 and rebind.done() and not rebind.cancelled()
    await _end(fleet)


async def test_on_windows_a_rebind_keeps_the_backoff_of_a_never_ready_exit_it_absorbs(
        monkeypatch):
    """Review: a ready worker's exit begins a rebind; a never-ready one's exit in the same look
    is absorbed by it, its backoff with it (no immediate relaunch of the failing slot)."""
    monkeypatch.setattr(GatewayWorkers, "watch_seconds", 0)
    fleet, channel, _clock, _metrics = _fleet(2, rebind_on_exit=True)
    slept: list[float] = []
    real_sleep = asyncio.sleep

    async def sleep(seconds, *args):
        if seconds > 0:
            slept.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    await fleet.start()
    channel.hello("gw-0")
    fleet.check()  # gw-0 ready, gw-1 never
    FakeTree.launched[0].code = 1
    FakeTree.launched[1].code = 4
    fleet.check()  # both in one look
    await _turns(5)
    assert slept[:1] == [GatewayWorkers.restart_seconds]
    assert all(m.backoff == 2 * GatewayWorkers.restart_seconds for m in fleet._members)
    await _end(fleet)
