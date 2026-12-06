"""What exists for this machine, and what this machine allows (§2.4).

    platform.py      Platform + PlatformPattern: decides which BUILDS exist (never measured memory)
    environment.py   Environment: Platform + this machine's measured limits
    memory_model.py  MemoryModel: unified | discrete; per-device budgets (0.5's HostMemory rule)
    env_checks.py    EnvCheck (ABC) + GlibcAtLeast, CudaDriverAtLeast, PythonInRange

A leaf package: imported by ``engines`` (a build's ``needs``) and by ``catalog`` (the
availability rule), never the reverse.
"""

from omnia_infer.environment.env_checks import (
           CudaDriverAtLeast,
           EnvCheck,
           GlibcAtLeast,
           PythonInRange,
)
from omnia_infer.environment.environment import Environment
from omnia_infer.environment.memory_model import MemoryModel
from omnia_infer.environment.platform import Platform, PlatformPattern

__all__ = ["CudaDriverAtLeast", "EnvCheck", "Environment", "GlibcAtLeast", "MemoryModel",
           "Platform", "PlatformPattern", "PythonInRange"]
