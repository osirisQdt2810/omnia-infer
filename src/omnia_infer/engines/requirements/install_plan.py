"""``InstallPlan``: an ordered tuple of :class:`~.requirement.Requirement`, and its total size."""

from __future__ import annotations

import dataclasses

from omnia_infer.engines.requirements.requirement import Requirement


@dataclasses.dataclass(frozen=True)
class InstallPlan:
    """What ``Prepare`` would do and download for one model's mode: the engine's requirements,
    in the order they are applied (a Python range before the lock that needs it, say)."""

    steps: tuple[Requirement, ...] = ()

    @property
    def total_mib(self) -> int:
        return sum(step.size_mib for step in self.steps)

    def describe(self) -> list[str]:
        return [step.describe() for step in self.steps]
