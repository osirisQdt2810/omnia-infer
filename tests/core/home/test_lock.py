"""``HomeLock``: one gateway per home, held by an OS lock (``flock`` on POSIX, ``msvcrt.locking``
on Windows) for the holder's whole life. A lock file no live process holds is stale whatever pid
it names: the OS may have handed that pid to an unrelated process since."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

import omnia_infer
from omnia_infer.core.home.lock import HomeInUse, HomeLock, PosixFileLock, WindowsFileLock

SOURCE_ROOT = str(Path(omnia_infer.__file__).resolve().parents[1])

#: Holds the lock on argv[1], says so, and holds it until stdin ends (or the process is killed).
HOLDER = """
import sys
from pathlib import Path
from omnia_infer.core.home.lock import HomeLock

HomeLock(Path(sys.argv[1])).acquire(8771)
print("held", flush=True)
sys.stdin.read()
"""


def _stale(path: Path, pid: int) -> None:
    path.write_text(json.dumps({"pid": pid, "port": 8771, "started": "x"}), encoding="utf-8")


def test_a_fresh_home_is_acquired(tmp_path):
    lock = HomeLock(tmp_path / "state" / "gateway.lock")
    lock.acquire(8721)

    holder = json.loads(lock.path.read_text())
    assert (holder["pid"], holder["port"]) == (os.getpid(), 8721)


def test_a_home_this_same_process_holds_is_refused_to_a_second_acquire(tmp_path):
    path = tmp_path / "gateway.lock"
    HomeLock(path).acquire(8721)

    with pytest.raises(HomeInUse, match=f"pid {os.getpid()} on port 8721"):
        HomeLock(path).acquire(8722)


def test_release_frees_the_home_and_names_no_holder(tmp_path):
    path = tmp_path / "gateway.lock"
    lock = HomeLock(path)
    lock.acquire(8721)

    lock.release()

    assert path.read_text() == ""
    HomeLock(path).acquire(8722)  # must not raise


def test_release_of_a_lock_never_acquired_touches_nothing(tmp_path):
    path = tmp_path / "gateway.lock"
    HomeLock(path).acquire(8721)

    HomeLock(path).release()

    with pytest.raises(HomeInUse):
        HomeLock(path).acquire(8722)


@pytest.mark.parametrize("pid", [os.getpid(), os.getppid()], ids=["own", "parent"])
def test_a_stale_lock_naming_a_live_unrelated_pid_is_free(tmp_path, caplog, pid):
    """The bug 0.8.1 fixes: a gateway died without cleaning up, the OS reused its pid for an
    unrelated process, and every later ``init``/``serve`` refused the home for good."""
    path = tmp_path / "gateway.lock"
    _stale(path, pid)

    with caplog.at_level(logging.INFO, logger="omnia_infer.core.home.lock"):
        HomeLock(path).acquire(8721)  # must not raise: no process holds the OS lock

    assert json.loads(path.read_text())["port"] == 8721
    assert [r.levelno for r in caplog.records] == [logging.INFO]
    assert f"pid {pid} (port 8771)" in caplog.records[0].getMessage()


def test_a_garbage_lock_file_is_treated_as_stale_not_fatal(tmp_path):
    path = tmp_path / "gateway.lock"
    path.write_text("not json", encoding="utf-8")

    HomeLock(path).acquire(8721)  # must not raise

    assert json.loads(path.read_text())["pid"] == os.getpid()


def test_a_freshly_created_lock_logs_nothing(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="omnia_infer.core.home.lock"):
        HomeLock(tmp_path / "gateway.lock").acquire(8721)

    assert caplog.records == []


class TestAnotherProcess:
    """A real second process holds the OS lock — the same as a live gateway — on every platform
    (on Windows CI this runs the real ``msvcrt.locking``)."""

    @staticmethod
    def _holder(path: Path) -> subprocess.Popen:
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            filter(None, [SOURCE_ROOT, os.environ.get("PYTHONPATH")]))}
        proc = subprocess.Popen([sys.executable, "-c", HOLDER, str(path)], env=env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert proc.stdout is not None and proc.stdout.readline().strip() == "held"
        return proc

    def test_a_home_a_live_gateway_holds_is_refused(self, tmp_path):
        path = tmp_path / "gateway.lock"
        proc = self._holder(path)
        try:
            with pytest.raises(HomeInUse, match=f"pid {proc.pid} on port 8771"):
                HomeLock(path).acquire(8721)
        finally:
            proc.communicate("", timeout=30)

    def test_a_killed_gateways_lock_is_free_though_its_file_names_it(self, tmp_path):
        path = tmp_path / "gateway.lock"
        proc = self._holder(path)
        proc.kill()
        proc.communicate(timeout=30)
        assert json.loads(path.read_text())["pid"] == proc.pid

        HomeLock(path).acquire(8721)  # must not raise: the OS dropped the dead holder's lock

        assert json.loads(path.read_text())["pid"] == os.getpid()


class FakeMsvcrt(types.ModuleType):
    """``msvcrt.locking`` as Windows answers it: ``LK_NBLCK`` on a byte some handle already
    locked raises ``OSError``."""

    LK_UNLCK = 0
    LK_NBLCK = 2

    def __init__(self, *, held: bool = False) -> None:
        super().__init__("msvcrt")
        self.held = held
        self.calls: list[tuple[int, int, int]] = []

    def locking(self, fd: int, mode: int, nbytes: int) -> None:
        self.calls.append((mode, os.lseek(fd, 0, os.SEEK_CUR), nbytes))
        if mode == self.LK_NBLCK:
            if self.held:
                raise OSError(13, "Permission denied")
            self.held = True
        elif mode == self.LK_UNLCK:
            self.held = False


@pytest.fixture
def on_windows(monkeypatch):
    """``os.name == "nt"`` with a fake ``msvcrt``, and ``fcntl.flock`` poisoned: the Windows
    path must never fall through to the POSIX lock."""
    import fcntl

    def poison(*args, **kwargs):
        raise AssertionError("must not call fcntl.flock on Windows")

    monkeypatch.setattr(fcntl, "flock", poison)
    monkeypatch.setattr(os, "name", "nt")
    msvcrt = FakeMsvcrt()
    monkeypatch.setitem(sys.modules, "msvcrt", msvcrt)
    return msvcrt


@pytest.mark.skipif(os.name == "nt", reason="fakes Windows on a POSIX interpreter")
class TestWindowsPath:
    def test_the_windows_lock_is_the_default_on_windows(self, on_windows):
        assert isinstance(HomeLock._platform_lock(), WindowsFileLock)

    def test_acquire_locks_one_byte_past_the_payload_without_blocking(self, tmp_path,
                                                                       on_windows):
        HomeLock(tmp_path / "gateway.lock").acquire(8721)

        assert on_windows.calls == [(FakeMsvcrt.LK_NBLCK, WindowsFileLock.OFFSET, 1)]

    def test_a_byte_another_handle_locked_is_refused(self, tmp_path, on_windows):
        path = tmp_path / "gateway.lock"
        _stale(path, 4242)
        on_windows.held = True

        with pytest.raises(HomeInUse, match="pid 4242 on port 8771"):
            HomeLock(path).acquire(8721)

    def test_a_stale_file_with_no_holder_is_taken(self, tmp_path, on_windows):
        path = tmp_path / "gateway.lock"
        _stale(path, 4242)

        HomeLock(path).acquire(8721)  # must not raise

        assert json.loads(path.read_text())["pid"] == os.getpid()

    def test_release_unlocks_the_same_byte(self, tmp_path, on_windows):
        lock = HomeLock(tmp_path / "gateway.lock")
        lock.acquire(8721)

        lock.release()

        assert on_windows.calls[-1] == (FakeMsvcrt.LK_UNLCK, WindowsFileLock.OFFSET, 1)
        assert not on_windows.held


@pytest.mark.skipif(os.name == "nt", reason="flock is POSIX only")
def test_the_posix_lock_is_the_default_elsewhere():
    assert isinstance(HomeLock._platform_lock(), PosixFileLock)
