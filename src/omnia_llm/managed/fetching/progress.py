"""Progress, as one JSON object per line on stdout, for a program to read (Omnia shows it)."""

from __future__ import annotations

import json
import sys
import time
from typing import IO, Callable, Optional

#: ``progress(done, total)`` in bytes.
Progress = Callable[[int, int], None]


class JsonLines:
    """Progress as one JSON object per line.

    ``{"event": "download", "name": ..., "done": bytes, "total": bytes}`` at most every
    ``every`` seconds and once at the end of each file, then whatever the command reports with
    :meth:`emit` (``ready``, ``error``).
    """

    def __init__(self, out: Optional[IO[str]] = None, every: float = 0.25) -> None:
        self._out = out or sys.stdout
        self._every = every
        self._last = 0.0

    def emit(self, event: str, **fields: object) -> None:
        self._out.write(json.dumps({"event": event, **fields}) + "\n")
        self._out.flush()

    def downloading(self, name: str) -> Progress:
        def progress(done: int, total: int) -> None:
            now = time.monotonic()
            if done >= total or now - self._last >= self._every:
                self._last = now
                self.emit("download", name=name, done=done, total=total)

        return progress
