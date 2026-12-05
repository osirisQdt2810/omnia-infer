"""One run of the setup API, as a client polls it (``GET /setup``'s ``job``).

A job moves ``fetching`` → ``applying`` → ``loading`` → ``done``, or ends ``failed`` (with a
stable ``error_code`` and an English ``error``) or ``cancelled``. ``idle`` is the job before the
first one. While it fetches, ``step`` says what (``engine``, ``gpu_libs``, ``model``), ``name``
which file, ``done``/``total`` its bytes, and ``percent`` the whole fetch's progress; ``-1`` when
there is nothing to count.
"""

from __future__ import annotations

import dataclasses
import uuid
from typing import Any

from omnia_infer.managed.fetching.progress import Progress


class SetupCancelled(Exception):
    """The job was cancelled; raised from a download's progress callback to end it there."""


class JobState:
    IDLE = "idle"
    FETCHING = "fetching"
    APPLYING = "applying"
    LOADING = "loading"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"

    RUNNING = (FETCHING, APPLYING, LOADING)


@dataclasses.dataclass
class SetupJob:
    """The state of one setup run, updated as it goes (progress from a download thread)."""

    id: str = ""
    state: str = JobState.IDLE
    #: What was asked for, as the server understood it.
    request: dict[str, Any] = dataclasses.field(default_factory=dict)
    step: str = ""
    name: str = ""
    done: int = 0
    total: int = 0
    error: str = ""
    error_code: str = ""
    #: Bytes the whole fetch downloads, and those of the files already finished.
    planned: int = 0
    finished: int = 0
    cancelled: bool = False

    @classmethod
    def start(cls, request: dict[str, Any], planned: int) -> SetupJob:
        return cls(id=uuid.uuid4().hex[:12],
                   state=JobState.FETCHING if planned else JobState.APPLYING,
                   request=request, planned=planned)

    @property
    def running(self) -> bool:
        return self.state in JobState.RUNNING

    @property
    def percent(self) -> int:
        if self.state == JobState.DONE:
            return 100
        if not self.planned:
            return -1
        return min(99, int((self.finished + self.done) * 100 / self.planned))

    def begin(self, state: str, step: str, name: str = "") -> None:
        self._carry()
        self.state, self.step, self.name = state, step, name

    def _carry(self) -> None:
        """Count the current file's bytes as finished, before the next file or step clears
        them; without it, a step change would drop its last file and the percent go back."""
        self.finished += self.total
        self.done = self.total = 0

    def progress(self, name: str) -> Progress:
        """The callback for one file's download.

        Raises (from the callback):
            SetupCancelled: the job was cancelled; the download ends and leaves nothing.
        """
        self._carry()
        self.name = name

        def tick(done: int, total: int) -> None:
            if self.cancelled:
                raise SetupCancelled()
            self.done, self.total = done, total

        return tick

    def cancel(self) -> None:
        self.cancelled = True

    def finish(self, state: str, error: str = "", error_code: str = "") -> None:
        self.state, self.error, self.error_code = state, error, error_code
        if state == JobState.DONE:
            self.step = self.name = ""

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "state": self.state, "request": self.request, "step": self.step,
                "name": self.name, "done": self.done, "total": self.total,
                "percent": self.percent, "error": self.error, "error_code": self.error_code}
