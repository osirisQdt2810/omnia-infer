"""``max_score``: the candidate with the highest weighted total."""

from __future__ import annotations

from typing import Sequence

from omnia_infer.inference.serving.routing.base import Picker, register_picker


@register_picker("max_score")
class MaxScorePicker(Picker):
    """The argmax; ties go to the lowest index (deterministic, as the least-loaded pick of
    0.11)."""

    def pick(self, totals: Sequence[float]) -> int:
        best = 0
        for index, total in enumerate(totals):
            if total > totals[best]:
                best = index
        return best
