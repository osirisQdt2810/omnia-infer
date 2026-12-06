"""``JobStep``: one step of a job's work."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omnia_infer.services.jobs.job import CancelToken
    from omnia_infer.services.jobs.monotonic_progress import MonotonicProgress


class JobStep(abc.ABC):
    @abc.abstractmethod
    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None: ...
