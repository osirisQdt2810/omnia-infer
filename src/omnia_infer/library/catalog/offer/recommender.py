"""What to recommend per kind × mode, within this machine's memory budget.

    ModeBudget   a mode's budget: where it runs, and how much memory it may take
    HostMemory   a mode's budget on this machine (the CPU's RAM rule, or one GPU's)
    Recommender  0.5's rule, unchanged — viable, fits the budget beside what shares the device,
                 one default per kind × mode
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Optional, Sequence

from omnia_infer.client.schemas.values import Mode

if TYPE_CHECKING:
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.library.catalog.models import ModeFit, ModelSpec


@dataclasses.dataclass(frozen=True)
class ModeBudget:
    #: ``cpu`` or ``gpu``: where the mode computes (a speech model's GPU mode is a real GPU:
    #: CUDA's, or Apple silicon's since 0.20).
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


class HostMemory:
    @staticmethod
    def budget(env: "Environment", mode: Mode, device_id: Optional[str] = None) -> ModeBudget:
        """``mode``'s budget on ``env``: the CPU's half-of-RAM (or RAM-minus-headroom) rule, or
        one GPU's (``device_id``, or — with none given — any one device's, for planning).

        Unified memory (the Mac) shares one pool between the CPU and the GPU: a GPU budget
        there is the same half-of-RAM figure as the CPU's, not a per-device one (there is no
        such thing on a Mac).
        """
        if mode is Mode.CPU or env.memory.kind == "unified":
            return ModeBudget("gpu" if mode is Mode.GPU else "cpu", env.memory.cpu_budget_mib)
        if device_id is not None:
            return ModeBudget("gpu", env.memory.budget_for(device_id))
        mib = next(iter(env.memory.device_budget_mib.values()), None)
        return ModeBudget("gpu", mib)
