"""``HomeLock``: one gateway per home (``state/gateway.lock``, pid + port).

A second ``serve`` on the same home must refuse at once (``home_in_use``), not start a second
``ModelManager`` that would launch every model twice onto the same devices.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional


class HomeInUse(RuntimeError):
    """Another gateway already holds this home."""


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    except AttributeError:  # pragma: no cover - os.kill(pid, 0) exists on Windows too
        return True
    return True


class HomeLock:
    def __init__(self, path: Path) -> None:
        self.path = path

    def acquire(self, port: int) -> None:
        """Raises :class:`HomeInUse` when a live gateway already holds this home."""
        existing = self._read()
        if existing is not None and _process_alive(existing.get("pid", -1)):
            raise HomeInUse(f"this home is already served by pid {existing['pid']} on port "
                            f"{existing.get('port')}; stop it, or use a different --home")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"pid": os.getpid(), "port": port,
                                   "started": time.strftime("%Y-%m-%dT%H:%M:%S")}),
                      encoding="utf-8")
        os.replace(tmp, self.path)

    def release(self) -> None:
        existing = self._read()
        if existing is not None and existing.get("pid") == os.getpid():
            self.path.unlink(missing_ok=True)

    def _read(self) -> Optional[dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return None
