"""Image engines.

    base.py        ImageEngine: the kind base (generations path)
    diffusers.py   DiffusersEngine: SDXL-Turbo and the like, CUDA/ROCm/Metal (no CPU build)
"""

from omnia_infer.engines.image import diffusers  # noqa: F401 - registers the engine
from omnia_infer.engines.image.base import ImageEngine

__all__ = ["ImageEngine"]
