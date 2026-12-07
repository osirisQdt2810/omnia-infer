"""``HostMemory``: a mode's budget on this machine (moved from 0.5's ``managed/modes``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from omnia_infer_client.schemas.common import Mode

from omnia_infer.catalog.offer.recommender import ModeBudget

if TYPE_CHECKING:
    from omnia_infer.devices.machine import Environment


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
