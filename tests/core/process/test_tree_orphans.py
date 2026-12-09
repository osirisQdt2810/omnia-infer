"""``ProcessTree.end_orphans`` and ``ProcessTree.pid``: the trees a dead owner left running are
ended by the leader ids it last reported (POSIX), and nothing is left to end where a closed job
already ended them (Windows)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import types

from omnia_infer.core.process import PosixProcessGroup, ProcessTree, WindowsJob
from tests.helpers import group_alive, posix_only


def test_pid_is_the_leaders():
    tree = PosixProcessGroup(types.SimpleNamespace(pid=4242))
    assert tree.pid == 4242


def test_the_base_ends_nothing():
    ProcessTree.end_orphans([1, 2, 3])  # nothing to call: no error, no signal


def test_a_windows_job_has_nothing_left_to_end(monkeypatch):
    monkeypatch.setattr(os, "kill", lambda *_args: (_ for _ in ()).throw(AssertionError))
    WindowsJob.end_orphans([4242])


@posix_only
def test_an_orphaned_group_is_killed_by_its_leaders_id():
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                               start_new_session=True)
    try:
        assert group_alive(sleeper.pid)
        PosixProcessGroup.end_orphans([sleeper.pid])
        assert sleeper.wait(timeout=10) != 0
        deadline = time.monotonic() + 10
        while group_alive(sleeper.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not group_alive(sleeper.pid)
    finally:
        if sleeper.poll() is None:
            sleeper.kill()
            sleeper.wait()


@posix_only
def test_a_group_already_gone_is_skipped_in_silence():
    done = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    done.wait(timeout=30)
    PosixProcessGroup.end_orphans([done.pid])
