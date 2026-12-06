"""``JsonLines``: progress as one JSON object per line on stdout, for a program to read (0.5's
``managed/fetching/progress.py``, moved unchanged)."""

from __future__ import annotations

import json
import sys
import time
from typing import IO, Optional

from omnia_infer.install.fetch.fetch_progress import FetchProgress


class JsonLines:
    """``{"event": "download", "name": ..., "done": bytes, "total": bytes}`` at most every
    ``every`` seconds and once at the end of each file, then whatever the command reports with
    :meth:`emit` (``ready``, ``error``)."""

    def __init__(self, out: Optional[IO[str]] = None, every: float = 0.25) -> None:
        self._out = out or sys.stdout
        self._every = every
        self._last = 0.0

    def emit(self, event: str, **fields: object) -> None:
        self._out.write(json.dumps({"event": event, **fields}) + "\n")
        self._out.flush()

    def downloading(self, name: str) -> FetchProgress:
        def progress(done: int, total: int) -> None:
            now = time.monotonic()
            if done >= total or now - self._last >= self._every:
                self._last = now
                self.emit("download", name=name, done=done, total=total)

        return progress
