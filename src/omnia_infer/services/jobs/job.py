"""``Job``: id, kind, target, state, progress and its own cancel signal."""

from __future__ import annotations

import dataclasses
import uuid
from typing import Optional

from omnia_infer.services.jobs.monotonic_progress import MonotonicProgress

#: A job's life, in order (never backwards once ``running``).
STATES = ("queued", "running", "done", "failed", "cancelled")


class CancelToken:
    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled


@dataclasses.dataclass
class Job:
    kind: str  # "prepare" | "fetch" | "selection" | "remove" | "migrate"
    target: str  # a model id, or "" (selection, migrate)
    id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "queued"
    message: str = ""
    error_code: Optional[str] = None
    progress: MonotonicProgress = dataclasses.field(default_factory=MonotonicProgress)
    cancel: CancelToken = dataclasses.field(default_factory=CancelToken)
    #: Which kinds this job may leave not-ready (``InferenceService``'s own check, so an
    #: unrelated kind keeps answering while this one is mid-pick); None means "every kind"
    #: (a ``migrate`` job, or any other kind this is never set for).
    affected_kinds: Optional[frozenset] = None

    @property
    def percent(self) -> float:
        return self.progress.value

    def to_schema(self):
        """This job as the wire shape (``omnia_infer_client.schemas.admin.jobs.Job``)."""
        from omnia_infer_client.schemas.admin.jobs import Job as JobSchema

        return JobSchema(id=self.id, kind=self.kind, target=self.target, state=self.state,
                         percent=self.percent, message=self.message, error_code=self.error_code)
