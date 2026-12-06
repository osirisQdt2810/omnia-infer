"""``Recommender``: 0.5's rule, unchanged — viable, fits the budget beside what shares the
device, one default per kind × mode."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:

    from omnia_infer.catalog.model_spec import ModelSpec
    from omnia_infer.catalog.model_variant import ModeFit


@dataclasses.dataclass(frozen=True)
class ModeBudget:
    #: ``cpu`` or ``gpu``: a speech model in GPU mode runs on the CPU off CUDA.
    runs_on: str
    #: None when it cannot be known (a Vulkan GPU says nothing about its memory).
    mib: Optional[int]


class Recommender:
    @staticmethod
    def fits(fit: "ModeFit", budget: ModeBudget, beside_mib: int = 0) -> Optional[bool]:
        if budget.mib is None:
            return None
        return fit.needs_mib <= budget.mib - beside_mib

    @classmethod
    def recommended(cls, fit: "ModeFit", budget: ModeBudget, beside_mib: int = 0) -> bool:
        return fit.viable and cls.fits(fit, budget, beside_mib) is not False

    @classmethod
    def default(cls, candidates: Sequence[tuple["ModelSpec", "ModeFit"]], budget: ModeBudget,
               beside_mib: int = 0) -> Optional["ModelSpec"]:
        """The one model to start with: the first recommended, in the given order; failing
        that, the smallest viable one; failing that, the smallest of all."""
        if not candidates:
            return None
        if budget.mib is not None:
            for model, fit in candidates:
                if cls.recommended(fit, budget, beside_mib):
                    return model
        viable = [(m, f) for m, f in candidates if f.viable] or list(candidates)
        return min(viable, key=lambda pair: pair[1].needs_mib)[0]
