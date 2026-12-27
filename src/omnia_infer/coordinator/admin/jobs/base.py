"""One step of a long task, and what it is given.

    MonotonicProgress   a percent that never goes back (0.4.2's rule)
    CancelToken         whether the task was asked to stop
    JobStep             the ABC every step implements: run(progress, cancel); freed_mib
"""

from __future__ import annotations

import abc


class MonotonicProgress:
    def __init__(self) -> None:
        self._value = 0.0

    @property
    def value(self) -> float:
        return self._value

    def set(self, value: float) -> None:
        self._value = max(self._value, min(100.0, value))

    def weighted(self, done: int, total: int, *, base: float, span: float) -> None:
        """``base + span * (done / total)`` — one step's share of a job's whole bar."""
        if total <= 0:
            self.set(base + span)
            return
        self.set(base + span * (done / total))


class CancelToken:
    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled


class JobStep(abc.ABC):
    #: Disk space this step freed, once it has run (a removal's own).
    freed_mib: int = 0

    @abc.abstractmethod
    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None: ...
