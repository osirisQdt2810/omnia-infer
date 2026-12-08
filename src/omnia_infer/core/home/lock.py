"""``HomeLock``: one gateway per home (``state/gateway.lock``).

A second ``serve`` on the same home must refuse at once (``home_in_use``), not start a second
``ModelManager`` that would launch every model twice onto the same devices.

The home is held by an OS lock on the lock file, taken for the holder's whole life: ``flock`` on
POSIX, ``msvcrt.locking`` on Windows. The OS drops it the moment its process ends, however it
ends (killed, force-closed with its parent), so a lock file no live process holds is stale
whatever pid it names — a pid the OS has since handed to an unrelated process included. The pid
and port written into the file only word a refusal.

Holds: ``HomeInUse``, ``PosixFileLock``, ``WindowsFileLock``, ``HomeLock``.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Optional, Protocol, Union

_LOG = logging.getLogger(__name__)


class HomeInUse(RuntimeError):
    """Another gateway already holds this home."""


class _FileLock(Protocol):
    def try_lock(self, fd: int) -> bool: ...

    def unlock(self, fd: int) -> None: ...


class PosixFileLock:
    """``flock``: tied to the open file, so a second open of the same file — in this process
    or another — is refused while the first holds it, and released when its process dies."""

    def try_lock(self, fd: int) -> bool:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def unlock(self, fd: int) -> None:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


class WindowsFileLock:
    """``msvcrt.locking`` on one byte, far past the pid + port at the file's start: a Windows
    lock is mandatory (no one else may read a locked byte), and a refusal must still read who
    holds the home."""

    #: The locked byte; locking past the end of a file is allowed.
    OFFSET = 1 << 20

    def try_lock(self, fd: int) -> bool:
        import msvcrt

        os.lseek(fd, self.OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
        except OSError:
            return False
        return True

    def unlock(self, fd: int) -> None:
        import msvcrt

        os.lseek(fd, self.OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]


class HomeLock:
    def __init__(self, path: Path, *, file_lock: Optional[_FileLock] = None) -> None:
        self.path = path
        self._file_lock = file_lock or self._platform_lock()
        self._fd: Optional[int] = None

    @staticmethod
    def _platform_lock() -> Union[PosixFileLock, WindowsFileLock]:
        return WindowsFileLock() if os.name == "nt" else PosixFileLock()

    def acquire(self, port: int) -> None:
        """Raises :class:`HomeInUse` when a live process already holds this home.

        Held until :meth:`release`, or until this process ends. Taking the OS lock is the one
        atomic "is this home free, and take it" step: the file is never removed (a removal
        between another process's open and its lock would let two hold the home at once), only
        emptied on release.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
        if not self._file_lock.try_lock(fd):
            os.close(fd)
            raise HomeInUse(self._refusal(self._read()))
        stale = self._read()
        if stale is not None:
            _LOG.info("replacing a stale gateway lock %s: pid %s (port %s) no longer holds it",
                      self.path, stale.get("pid"), stale.get("port"))
        payload = json.dumps({"pid": os.getpid(), "port": port,
                              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}).encode("utf-8")
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, payload)
        self._fd = fd

    def release(self) -> None:
        """Frees the home, if this lock holds it; a no-op otherwise."""
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            os.ftruncate(fd, 0)
            self._file_lock.unlock(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _refusal(holder: Optional[dict]) -> str:
        if holder is None:  # the holder has not written its pid yet
            return ("this home is already served by another process; stop it, or use a "
                    "different --home")
        return (f"this home is already served by pid {holder.get('pid')} on port "
                f"{holder.get('port')}; stop it, or use a different --home")

    def _read(self) -> Optional[dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None
