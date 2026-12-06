"""``MonotonicProgress``: 0.4.2's rule — percent never goes back."""

from __future__ import annotations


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
