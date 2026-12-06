"""``StdinWatch``: stop ``uvicorn.Server`` gracefully, models first, once stdin reaches its end.

How a parent that may die without a word (killed from a task manager) ends the gateway: its
end of the pipe closes with it, whatever killed it. Without a stdin at all, that is now. Ported
unchanged from 0.5's ``ServeCommand._exit_when_stdin_closes``.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import uvicorn


class StdinWatch:
    def __init__(self, server: "uvicorn.Server") -> None:
        self._server = server

    def start(self) -> None:
        threading.Thread(target=self._watch, name="exit-with-stdin", daemon=True).start()

    def _watch(self) -> None:
        try:
            fd = sys.stdin.fileno() if sys.stdin is not None else -1
            while fd >= 0 and os.read(fd, 4096):
                pass
        except (OSError, ValueError):
            pass
        self._server.should_exit = True
