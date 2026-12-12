"""``GatewayWorkers``: N workers spawned with the secret and the log format in their environment
(never in argv) and the listening socket's descriptor alone; an exit forgotten at once and
started again after a backoff that doubles and resets once the worker is ready; a silent worker
fenced; a drain told and waited for, a kill when a second signal comes. Processes are stand-ins
on a fake clock here; the cluster and chaos tests run real ones."""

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

    def connected(self):
        return dict(self.pongs)

    def ready(self):
        return set(self.ready_ids)

    def forget(self, worker_id):
        self.forgotten.append(worker_id)
        self.pongs.pop(worker_id, None)
        self.ready_ids.discard(worker_id)

    def drain_all(self):
        self.drained += 1

    def hello(self, worker_id, ready=True):
        self.pongs[worker_id] = self.clock()
        if ready:
            self.ready_ids.add(worker_id)


class Listener:
    def inherit_fd(self):
        return 17


@pytest.fixture(autouse=True)
def _fresh_trees():
    FakeTree.launched = []


async def _end(fleet: GatewayWorkers) -> None:
    fleet.kill()
    await fleet.drain()


def _fleet(count: int = 2):
    clock = Clock()
    channel = Channel(clock)
    metrics = GatewayProcessMetrics(MetricRegistry(), "supervisor", supervisor=True)
    fleet = GatewayWorkers(count, lambda spec: ["gateway", "--worker-id", spec.worker_id],
                           channel, Listener(), secret=SECRET, log_format="json",
                           metrics=metrics, process_tree=FakeTree, clock=clock)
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
