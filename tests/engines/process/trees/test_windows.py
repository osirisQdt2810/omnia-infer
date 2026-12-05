"""Windows: a model's processes live in a job object, asked to stop first and then ended.

The Win32 calls are a stand-in (:class:`FakeJobApi`) everywhere but in ``TestOnWindows``, which
runs real processes in a real job on a Windows machine.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time

import pytest

from omnia_infer.engines import ENGINES
from omnia_infer.engines.process.trees import WindowsJob
from omnia_infer.engines.process.trees import windows as windows_module
from tests.helpers import fake_probe, gpu, spec, windows_only


class FakeLeader:
    """A leader process: running until ended, by itself or with its job."""

    def __init__(self, pid=4242):
        self.pid = pid
        self.code = None
        self.killed = False

    def poll(self):
        return self.code

    def kill(self):
        self.killed = True
        self.code = 1

    def wait(self, timeout=None):
        return self.code


class FakeJobApi:
    """The Win32 calls, recorded. A job holds ``members`` processes until it is terminated."""

    def __init__(self, *, console=True, members=2, leader=None, assign_fails=False,
                 break_fails=False):
        self.console = console
        self.members = members
        self.leader = leader
        self.assign_fails = assign_fails
        self.break_fails = break_fails
        self.calls: list[tuple] = []
        #: What a CTRL_BREAK does to the leader: nothing, unless a test says otherwise.
        self.on_break = lambda: None

    def create(self):
        self.calls.append(("create",))
        return 77

    def assign(self, job, pid):
        self.calls.append(("assign", job, pid))
        if self.assign_fails:
            raise OSError("AssignProcessToJobObject failed")

    def terminate(self, job):
        self.calls.append(("terminate", job))
        self.members = 0
        if self.leader is not None and self.leader.code is None:
            self.leader.code = windows_module.KILLED_EXIT_CODE

    def active_processes(self, job):
        return self.members

    def close(self, job):
        self.calls.append(("close", job))

    def has_console(self):
        return self.console

    def send_break(self, pid):
        """As on a real machine: without a console the break returns quietly and reaches no
        one (what a gateway started by Omnia, with CREATE_NO_WINDOW, saw on Windows 11)."""
        if self.break_fails:
            raise OSError("GenerateConsoleCtrlEvent failed")
        self.calls.append(("break", pid))
        if self.console:
            self.on_break()

    def named(self, name):
        return [call for call in self.calls if call[0] == name]


@pytest.fixture
def launched(monkeypatch):
    """``launch(api)`` starts a fake leader through WindowsJob.launch; the Popen kwargs are kept."""
    seen = {}

    def launch(api, leader=None):
        leader = leader or FakeLeader()
        api.leader = leader

        def popen(argv, **kwargs):
            seen.update(kwargs, argv=argv)
            return leader

        monkeypatch.setattr(WindowsJob, "api", api)
        monkeypatch.setattr(windows_module.subprocess, "Popen", popen)
        return WindowsJob.launch(["llama-server"], env={}, stdout=None, stderr=None), seen

    return launch


class TestLaunching:
    def test_the_leader_is_put_in_a_new_job(self, launched):
        api = FakeJobApi()
        job, _ = launched(api)
        assert api.calls == [("create",), ("assign", 77, 4242)]
        assert job.poll() is None

    def test_it_leads_a_process_group_of_its_own_so_a_break_reaches_it_alone(self, launched):
        _, seen = launched(FakeJobApi(console=True))
        assert seen["creationflags"] == windows_module.CREATE_NEW_PROCESS_GROUP

    def test_it_never_shares_the_gateways_stdin(self, launched):
        """A gateway ended by its stdin blocks a thread reading that pipe; a model sharing it
        hung in its first look at stdin, and never answered."""
        _, seen = launched(FakeJobApi())
        assert seen["stdin"] is windows_module.subprocess.DEVNULL

    def test_without_a_console_to_share_it_opens_no_window(self, launched):
        """Started by Omnia, the gateway has no console: a console program would open one."""
        _, seen = launched(FakeJobApi(console=False))
        assert seen["creationflags"] & windows_module.CREATE_NO_WINDOW

    def test_a_leader_that_cannot_join_is_ended_and_the_job_closed(self, launched):
        api = FakeJobApi(assign_fails=True)
        leader = FakeLeader()
        with pytest.raises(OSError):
            launched(api, leader)
        assert leader.killed and api.named("close") == [("close", 77)]

    def test_a_leader_gone_before_it_could_join_is_left_to_report_its_exit(self, launched):
        """A bad binary exits at once: the start then says so, with its exit code."""
        api = FakeJobApi(assign_fails=True)
        leader = FakeLeader()
        leader.code = 3
        job, _ = launched(api, leader)
        assert job.poll() == 3


class TestStopping:
    def test_a_stop_asks_first(self, launched):
        api = FakeJobApi()
        job, _ = launched(api)
        job.terminate()
        assert api.named("break") == [("break", 4242)] and api.named("terminate") == []

    def test_without_a_console_to_ask_through_it_ends_the_job(self, launched):
        """No break at all: sent without a console it raises nothing and reaches no one."""
        api = FakeJobApi(console=False)
        job, _ = launched(api)
        job.terminate()
        assert api.named("break") == [] and api.named("terminate") == [("terminate", 77)]

    def test_a_break_that_cannot_be_sent_ends_the_job(self, launched):
        api = FakeJobApi(break_fails=True)
        job, _ = launched(api)
        job.terminate()
        assert api.named("terminate") == [("terminate", 77)]

    def test_a_kill_ends_every_process_in_the_job(self, launched):
        api = FakeJobApi()
        job, _ = launched(api)
        job.kill()
        assert api.named("terminate") == [("terminate", 77)] and api.members == 0

    def test_a_leader_found_exited_takes_the_rest_of_the_job_with_it(self, launched):
        """As on POSIX: a worker left behind by a crash would hold the port and the memory."""
        api = FakeJobApi()
        job, _ = launched(api)
        api.leader.code = 9
        assert job.poll() == 9 and job.over
        assert api.named("terminate") == [("terminate", 77)]
        job.poll()
        assert len(api.named("terminate")) == 1

    def test_a_tree_that_is_over_is_not_asked_again(self, launched):
        api = FakeJobApi()
        job, _ = launched(api)
        api.leader.code = 0
        job.terminate()
        assert api.named("break") == []


class TestGone:
    async def test_it_waits_for_the_job_to_empty_then_closes_it(self, launched):
        api = FakeJobApi()
        job, _ = launched(api)
        asyncio.get_running_loop().call_later(0.1, setattr, api, "members", 0)
        assert await job.gone(within=5.0)
        assert api.named("close") == [("close", 77)]
        assert await job.gone(within=0.0)  # closed: nothing left to wait for

    async def test_the_wait_gives_up_at_its_deadline_and_lets_the_job_go(self, launched):
        """Closed, the job ends what is still in it, and the gateway keeps no handle for it."""
        api = FakeJobApi()
        job, _ = launched(api)
        assert not await job.gone(within=0.1)
        assert api.named("close") == [("close", 77)]


class TestTheEngineStopsIt:
    """ProcessEngine on Windows: CTRL_BREAK, the grace period, then the job is ended."""

    def _engine(self, paths, monkeypatch, api):
        monkeypatch.setattr(WindowsJob, "api", api)
        engine = ENGINES.get("vllm")(spec(), fake_probe([gpu(7)]), paths)
        engine.shutdown_grace_seconds = 0.3
        engine.kill_wait_seconds = 0.3
        engine._port.released = lambda within: asyncio.sleep(0)
        leader = FakeLeader()
        api.leader = leader
        engine._group, engine._device = WindowsJob(leader, api.create(), api), gpu(7)
        return engine, leader

    async def test_a_model_that_takes_the_break_exits_on_its_own(self, paths, monkeypatch):
        """Within the grace period, by itself: the job is ended only for what it left behind."""
        api = FakeJobApi()
        engine, leader = self._engine(paths, monkeypatch, api)
        engine.shutdown_grace_seconds = 5.0
        api.on_break = lambda: setattr(leader, "code", 0)
        started = time.monotonic()
        await engine.stop("idle")
        assert time.monotonic() - started < 1.0
        assert leader.code == 0 and not engine.running

    async def test_a_model_that_ignores_the_break_is_ended_after_the_grace(self, paths,
                                                                          monkeypatch):
        api = FakeJobApi()
        engine, _ = self._engine(paths, monkeypatch, api)
        started = time.monotonic()
        await engine.stop("idle")
        assert api.named("break") and api.named("terminate")
        assert time.monotonic() - started >= engine.shutdown_grace_seconds
        assert api.named("close") == [("close", 77)]

    async def test_without_a_console_the_job_is_ended_at_once(self, paths, monkeypatch):
        """A gateway started by Omnia has no console: its break would succeed and do nothing,
        so a stop used to wait out the whole grace period with the model still loaded."""
        api = FakeJobApi(console=False)
        engine, leader = self._engine(paths, monkeypatch, api)
        engine.shutdown_grace_seconds = 5.0
        started = time.monotonic()
        await engine.stop("gateway shutting down")
        assert time.monotonic() - started < 1.0
        assert api.named("break") == [] and api.named("terminate")
        assert leader.code == windows_module.KILLED_EXIT_CODE and not engine.running


#: Starts a child that sleeps, prints the child's pid, then sleeps itself.
_PARENT_OF_A_SLEEPER = [sys.executable, "-c", (
    "import subprocess, sys, time; "
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
    "print(child.pid, flush=True); time.sleep(120)")]


def _alive(pid: int) -> bool:
    found = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                           text=True).stdout
    return str(pid) in found


def _child_of(out) -> int:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        out.seek(0)
        text = out.read().decode().strip()
        if text:
            return int(text.splitlines()[0])
        time.sleep(0.05)
    raise AssertionError("the leader never started its child")


@windows_only
class TestOnWindows:
    """Real processes in a real job object."""

    async def test_a_kill_ends_the_children_too(self, tmp_path):
        with open(tmp_path / "out.txt", "w+b") as out:
            job = WindowsJob.launch(_PARENT_OF_A_SLEEPER, env=None, stdout=out, stderr=out)
            child = _child_of(out)
            assert _alive(child)
            job.kill()
            assert await job.gone(within=10)
            assert job.leader.wait(timeout=10) is not None
            assert not _alive(child)

    async def test_closing_the_job_ends_its_processes(self, tmp_path):
        """What happens when the gateway dies: Windows closes its handles, the job with them."""
        with open(tmp_path / "out.txt", "w+b") as out:
            job = WindowsJob.launch(_PARENT_OF_A_SLEEPER, env=None, stdout=out, stderr=out)
            child = _child_of(out)
            job._close()
            assert job.leader.wait(timeout=10) is not None
            deadline = time.monotonic() + 10
            while _alive(child) and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
            assert not _alive(child)

