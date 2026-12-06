"""``CudaLibsPins``: unpacking the shared CUDA runtime's wheel, keeping only its libraries
(§2.4 "Download economy" — cudart/cuBLAS/cuBLASLt, fetched once under ``bin/cuda/<ver>/`` and
reference-counted like an engine env).

Moved from 0.5's ``managed/pins/gpu_libs.py`` ``CudaLibs.wanted``; the pin data itself (URL,
size, SHA-256 per platform) lives with the engines that need it (``GpuLibsRequirement``).
"""

from __future__ import annotations

import zipfile
from pathlib import Path, PurePosixPath


class CudaLibsPins:
    @staticmethod
    def wanted(member: str) -> bool:
        """Whether a wheel's ``member`` is one of the libraries kept: a shared library in an
        ``nvidia/<package>/lib`` or ``bin`` folder."""
        parts = PurePosixPath(member).parts
        if len(parts) != 4 or parts[0] != "nvidia" or parts[2] not in ("lib", "bin"):
            return False
        name = parts[3]
        return name.endswith(".dll") or ".so" in name

    @classmethod
    def install(cls, version: str, wheel: Path, dest: Path) -> Path:
        """Unpack ``wheel``'s wanted members into ``dest/<version>/``; that folder's path."""
        target = dest / version
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(wheel) as bundle:
            for name in bundle.namelist():
                if cls.wanted(name):
                    (target / Path(name).name).write_bytes(bundle.read(name))
        return target
