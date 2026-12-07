"""``HomeLock``: one gateway per home (``state/gateway.lock``, pid + port).

A second ``serve`` on the same home must refuse at once (``home_in_use``), not start a second
``ModelManager`` that would launch every model twice onto the same devices.

Holds: ``HomeInUse``, ``WindowsProcessCheck``, ``HomeLock``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional


class HomeInUse(RuntimeError):
    """Another gateway already holds this home."""


class WindowsProcessCheck:
    """Whether a pid is still alive, through ``OpenProcess``/``GetExitCodeProcess`` — never
    ``os.kill(pid, 0)``, which on Windows does not check anything of the sort: it sends
    ``CTRL_C_EVENT`` to the CALLER's own console process group (the same mechanism
    ``serving.process.trees.windows.JobApi`` uses for a real ``CTRL_BREAK``), so a stale lock
    could be read as live, or worse, interrupt this very process. A stand-in replaces this in
    tests, the same way ``JobApi`` is stood in for."""

    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _STILL_ACTIVE = 259

    def alive(self, pid: int) -> bool:
        import ctypes
        from ctypes import wintypes

        k32: "ctypes.WinDLL" = ctypes.WinDLL(  # type: ignore[attr-defined]
            "kernel32", use_last_error=True)
        handle = k32.OpenProcess(self._PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False  # no such process, or one this account cannot even query
        try:
            exit_code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == self._STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)


def _process_alive(pid: int, *, windows_check: Optional[WindowsProcessCheck] = None) -> bool:
    if os.name == "nt":
        return (windows_check or WindowsProcessCheck()).alive(pid)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class HomeLock:
    def __init__(self, path: Path, *, windows_check: Optional[WindowsProcessCheck] = None
                ) -> None:
        self.path = path
        self._windows_check = windows_check

    def acquire(self, port: int) -> None:
        """Raises :class:`HomeInUse` when a live gateway already holds this home.

        ``O_EXCL`` makes "is this home free" and "take it" ONE atomic step: two ``acquire()``s
        racing a fresh home can never both believe they won (a separate check-then-write, even
        with the write itself done atomically via a temp file + ``os.replace``, still leaves a
        window between the two where both could see it free).
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"pid": os.getpid(), "port": port,
                              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}).encode("utf-8")
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError as exc:
                existing = self._read()
                if existing is not None and _process_alive(existing.get("pid", -1),
                                                            windows_check=self._windows_check):
                    raise HomeInUse(
                        f"this home is already served by pid {existing['pid']} on port "
                        f"{existing.get('port')}; stop it, or use a different --home") from exc
                # No live process holds it (or the file was never a real lock at all): clear
                # the stale one and retry the exclusive create.
                self.path.unlink(missing_ok=True)
                continue
            else:
                with os.fdopen(fd, "wb") as f:
                    f.write(payload)
                return

    def release(self) -> None:
        existing = self._read()
        if existing is not None and existing.get("pid") == os.getpid():
            self.path.unlink(missing_ok=True)

    def _read(self) -> Optional[dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return None
