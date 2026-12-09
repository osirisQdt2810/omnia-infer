"""``round_robin``: each candidate in turn, whatever the scores (the baseline the router is
measured against)."""

from __future__ import annotations

from typing import Sequence

from omnia_infer.inference.serving.routing.base import Picker, register_picker


@register_picker("round_robin")
class RoundRobinPicker(Picker):
    """Its own counter, modulo the number of candidates; no scorer runs."""

    uses_scores = False

    def __init__(self) -> None:
        self._turn = 0

    def pick(self, totals: Sequence[float]) -> int:
        index = self._turn % len(totals)
        self._turn += 1
        return index
