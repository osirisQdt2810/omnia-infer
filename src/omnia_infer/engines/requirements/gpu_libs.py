"""``GpuLibsRequirement``: the shared CUDA runtime (cudart/cuBLAS/cuBLASLt), CUDA builds only.

Fetched once under ``bin/cuda/<ver>/`` and reference-counted like an engine env (§2.4
"Download economy"): llama.cpp's CUDA build and faster-whisper's CUDA build both point at it, so
preparing the second engine after the first reuses it rather than downloading it twice.
"""

from __future__ import annotations

import dataclasses

from omnia_infer.engines.requirements.requirement import Requirement


@dataclasses.dataclass(frozen=True)
class GpuLibsRequirement(Requirement):
    #: The folder name under ``bin/cuda/`` this set of wheels unpacks into (e.g. "12.8").
    version: str
    #: The pinned wheel (a zip archive) the libraries are taken out of.
    url: str
    sha256: str
    wheels_mib: int

    @property
    def size_mib(self) -> int:
        return self.wheels_mib

    def describe(self) -> str:
        return "GPU libraries"
