"""``PythonRequirement``: the interpreter range an engine's env needs (kokoro: ``>=3.10,<3.13``).

Downloads nothing of its own (:attr:`size_mib` is 0): it only narrows which standalone Python
:class:`~omnia_infer.install.env.PythonProvisioner` provisions for the env, whose own size is
the ``bin/`` download that already happens server-side, counted once, not per engine.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from omnia_infer.engines.requirements.requirement import Requirement


@dataclasses.dataclass(frozen=True)
class PythonRequirement(Requirement):
    minimum: tuple[int, int]
    #: Exclusive upper bound; None for "any newer 3.x" (kokoro needs ``< (3, 13)``).
    maximum: Optional[tuple[int, int]] = None

    @property
    def size_mib(self) -> int:
        return 0

    def describe(self) -> str:
        return "a Python interpreter"

    def satisfied_by(self, version: tuple[int, int]) -> bool:
        return self.minimum <= version and (self.maximum is None or version < self.maximum)
