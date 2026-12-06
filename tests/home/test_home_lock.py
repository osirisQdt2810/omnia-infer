"""``HomeLock``: one gateway per home, taken with ``O_EXCL`` (check-and-take in one atomic
step) and checked for life through the right primitive on each platform — never
``os.kill(pid, 0)`` on Windows, which does not check anything of the sort there."""

from __future__ import annotations

import os

import pytest

from omnia_infer.home.home_lock import HomeInUse, HomeLock, WindowsProcessCheck


class FakeWindowsCheck:
    def __init__(self, alive_pids: set[int]) -> None:
        self.alive_pids = alive_pids
        self.asked: list[int] = []

    def alive(self, pid: int) -> bool:
        self.asked.append(pid)
        return pid in self.alive_pids


def test_a_fresh_home_is_acquired_with_no_prior_read(tmp_path):
    lock = HomeLock(tmp_path / "gateway.lock")
    lock.acquire(8721)
    assert lock.path.is_file()


def test_a_home_this_same_process_holds_is_refused_to_a_second_acquire(tmp_path):
    path = tmp_path / "gateway.lock"
    HomeLock(path).acquire(8721)

    with pytest.raises(HomeInUse, match=str(os.getpid())):
        HomeLock(path).acquire(8722)


def test_release_only_removes_this_processs_own_lock(tmp_path):
    path = tmp_path / "gateway.lock"
    lock = HomeLock(path)
    lock.acquire(8721)

    lock.release()

    assert not path.is_file()


def test_a_stale_lock_a_dead_pid_left_behind_is_silently_reclaimed(tmp_path):
    path = tmp_path / "gateway.lock"
    path.write_text('{"pid": 999999999, "port": 1, "started": "x"}', encoding="utf-8")

    HomeLock(path).acquire(8721)  # must not raise: 999999999 is not alive

    import json

    assert json.loads(path.read_text())["pid"] == os.getpid()


def test_a_garbage_lock_file_is_treated_as_stale_not_fatal(tmp_path):
    path = tmp_path / "gateway.lock"
    path.write_text("not json", encoding="utf-8")

    HomeLock(path).acquire(8721)  # must not raise

    assert path.is_file()


def test_on_windows_a_live_pid_is_checked_through_open_process_not_os_kill(tmp_path, monkeypatch):
    """``os.kill(pid, 0)`` on Windows sends ``CTRL_C_EVENT`` instead of checking anything —
    ``HomeLock`` must go through the injected check on that platform, never ``os.kill``."""
    monkeypatch.setattr(os, "name", "nt")

    def poison(*args, **kwargs):
        raise AssertionError("must not call os.kill on Windows")

    monkeypatch.setattr(os, "kill", poison)
    path = tmp_path / "gateway.lock"
    path.write_text('{"pid": 4242, "port": 1, "started": "x"}', encoding="utf-8")
    check = FakeWindowsCheck(alive_pids={4242})

    with pytest.raises(HomeInUse):
        HomeLock(path, windows_check=check).acquire(8721)

    assert check.asked == [4242]


def test_on_windows_a_dead_pid_is_reclaimed_through_the_same_check(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "name", "nt")
    path = tmp_path / "gateway.lock"
    path.write_text('{"pid": 4242, "port": 1, "started": "x"}', encoding="utf-8")
    check = FakeWindowsCheck(alive_pids=set())

    HomeLock(path, windows_check=check).acquire(8721)  # must not raise

    assert check.asked == [4242]


def test_windows_process_check_is_the_real_default_on_windows(tmp_path, monkeypatch):
    """No ``windows_check`` given: the real :class:`WindowsProcessCheck` is used, not skipped."""
    monkeypatch.setattr(os, "name", "nt")
    calls = []
    monkeypatch.setattr(WindowsProcessCheck, "alive", lambda self, pid: calls.append(pid) or False)
    path = tmp_path / "gateway.lock"
    path.write_text('{"pid": 4242, "port": 1, "started": "x"}', encoding="utf-8")

    HomeLock(path).acquire(8721)  # must not raise: the real check says 4242 is dead

    assert calls == [4242]
