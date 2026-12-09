"""``AgentFleet``: its plan (one agent per GPU it may use, then the CPU); the secret in each
agent's environment and never in its argv; an exit lost at once, its engines ended, and the
agent started again after a backoff that doubles and resets; an agent lost but alive for too
long killed, fenced and started again; ``stop`` asks, then kills. Processes are stand-ins
here; the cluster tests run real ones."""

from __future__ import annotations

import pytest

from omnia_infer.inference.agents.coordinator import AgentDirectory, AgentFleet, AgentSpec
from omnia_infer.inference.agents.protocol import SECRET_ENV, Registration
from tests.helpers import fake_probe, gpu

SECRET = "s3cret-for-this-run"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class FakeTree:
    """An agent process: alive until a test ends it, or it is killed."""

    launched: list["FakeTree"] = []
    orphans: list[tuple[int, ...]] = []
    _pids = iter(range(100, 10_000))

    def __init__(self, argv, env):
        self.argv, self.env = argv, env
        self.pid = next(FakeTree._pids)
        self.code = None
        self.signals: list[str] = []
        self.ignores_terminate = False

    @classmethod
    def launch(cls, argv, *, env, stdout, stderr):
        tree = cls(argv, env)
        cls.launched.append(tree)
        return tree

    @classmethod
    def end_orphans(cls, pids):
        cls.orphans.append(tuple(pids))

    def poll(self):
        return self.code

    def terminate(self):
        self.signals.append("term")
        if not self.ignores_terminate:
            self.code = 0

    def kill(self):
        self.signals.append("kill")
        self.code = -9

    async def exited(self, within):
        return self.code is not None

    async def gone(self, within):
        return True


@pytest.fixture(autouse=True)
def _fresh_trees():
    FakeTree.launched, FakeTree.orphans = [], []


TWO = (AgentSpec("nvidia-0", "nvidia", (0,)), AgentSpec("cpu", "cpu"))


def _fleet(tmp_path, specs=TWO):
    clock = Clock()
    directory = AgentDirectory(clock=clock)
    fleet = AgentFleet(specs, lambda spec, url: ["agent", "--agent-id", spec.agent_id, url],
                       directory, secret=SECRET, logs_dir=tmp_path, process_tree=FakeTree,
                       clock=clock)
    return fleet, directory, clock


def test_the_plan_is_one_agent_per_gpu_it_may_use_then_the_cpu():
    gpus = fake_probe([gpu(0), gpu(1), gpu(2)])
    gpus.indices = frozenset({0, 2})
    plan = AgentFleet.plan({"cpu": fake_probe([gpu(0, backend="cpu")], backend="cpu"),
                            "nvidia": gpus}, "nvidia")
    assert plan == (AgentSpec("nvidia-0", "nvidia", (0,)), AgentSpec("nvidia-2", "nvidia", (2,)),
                    AgentSpec("cpu", "cpu"))
    assert AgentFleet.plan({"cpu": fake_probe([], backend="cpu")}, None) == (
        AgentSpec("cpu", "cpu"),)


async def test_the_secret_is_in_the_environment_never_in_argv(tmp_path):
    fleet, _directory, _clock = _fleet(tmp_path)
    await fleet.start("http://127.0.0.1:9")
    try:
        assert [t.argv[2] for t in FakeTree.launched] == ["nvidia-0", "cpu"]
        for tree in FakeTree.launched:
            assert tree.env[SECRET_ENV] == SECRET
            assert all(SECRET not in arg for arg in tree.argv)
        assert (tmp_path / "agent-nvidia-0.log").is_file()
        assert fleet.pid_of("cpu") == FakeTree.launched[1].pid and fleet.pid_of("x") == 0
    finally:
        await fleet.stop()


async def test_an_exit_is_lost_at_once_its_engines_ended_and_it_restarts(tmp_path):
    fleet, directory, clock = _fleet(tmp_path, (AgentSpec("nvidia-0", "nvidia", (0,)),))
    await fleet.start("http://127.0.0.1:9")
    lost = []
    directory.on_lost(lost.append)
    directory.register(Registration("nvidia-0"))
    directory.session("nvidia-0").pids = lambda: (4242,)
    [first] = FakeTree.launched
    first.code = -9
    fleet.check()
    assert lost == ["nvidia-0"] and directory.session("nvidia-0").lost_reason == "exited"
    assert FakeTree.orphans == [(4242,)]
    clock.now += AgentFleet.restart_seconds - 0.1
    fleet.check()
    assert len(FakeTree.launched) == 1
    clock.now += 0.2
    fleet.check()
    assert len(FakeTree.launched) == 2
    await fleet.stop()


async def test_a_clean_exit_leaves_no_orphans_to_end(tmp_path):
    fleet, directory, _clock = _fleet(tmp_path, (AgentSpec("cpu", "cpu"),))
    await fleet.start("http://127.0.0.1:9")
    directory.register(Registration("cpu"))
    FakeTree.launched[0].code = 0
    fleet.check()
    assert FakeTree.orphans == []
    await fleet.stop()


async def test_the_backoff_doubles_while_it_fails_and_resets_once_it_registers(tmp_path):
    fleet, directory, clock = _fleet(tmp_path, (AgentSpec("cpu", "cpu"),))
    await fleet.start("http://127.0.0.1:9")
    waits = []
    for _ in range(3):
        FakeTree.launched[-1].code = 1
        fleet.check()
        began, count = clock.now, len(FakeTree.launched)
        while len(FakeTree.launched) == count:
            clock.now += 0.5
            fleet.check()
        waits.append(round(clock.now - began))
    assert waits == [5, 10, 20]
    directory.register(Registration("cpu"))
    fleet.check()
    FakeTree.launched[-1].code = 1
    fleet.check()
    began, count = clock.now, len(FakeTree.launched)
    while len(FakeTree.launched) == count:
        clock.now += 0.5
        fleet.check()
    assert round(clock.now - began) == 5, "registered: the backoff starts over"
    await fleet.stop()


async def test_lost_but_alive_for_three_leases_is_killed_fenced_and_restarted(tmp_path):
    fleet, directory, clock = _fleet(tmp_path, (AgentSpec("nvidia-0", "nvidia", (0,)),))
    await fleet.start("http://127.0.0.1:9")
    directory.register(Registration("nvidia-0"))
    directory.session("nvidia-0").pids = lambda: (77,)
    clock.now += directory.lease_seconds + 0.1
    directory.expire()
    session = directory.session("nvidia-0")
    [tree] = FakeTree.launched
    clock.now += 3 * directory.lease_seconds - 0.2
    fleet.check()
    assert tree.signals == []
    clock.now += 0.3
    fleet.check()
    assert tree.signals == ["kill"] and FakeTree.orphans == [session.pids()]
    fleet.check()  # its exit: not a second loss
    assert session.lost_reason == "lease"
    clock.now += AgentFleet.restart_seconds
    fleet.check()
    assert len(FakeTree.launched) == 2
    clock.now += 10 * directory.lease_seconds
    fleet.check()
    assert FakeTree.launched[1].signals == [], "its last run's lost session is not its own"
    await fleet.stop()


async def test_stop_asks_then_kills(tmp_path):
    fleet, _directory, _clock = _fleet(tmp_path)
    await fleet.start("http://127.0.0.1:9")
    polite, stubborn = FakeTree.launched
    stubborn.ignores_terminate = True
    await fleet.stop()
    assert polite.signals == ["term"] and stubborn.signals == ["term", "kill"]
    fleet.check()
    assert len(FakeTree.launched) == 2, "a stopped fleet starts nothing"
