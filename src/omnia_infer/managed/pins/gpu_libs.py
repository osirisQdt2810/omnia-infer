"""The CUDA libraries speech recognition needs on an NVIDIA GPU, pinned by size and SHA-256.

CTranslate2 (faster-whisper's engine) loads cuBLAS 12 when it runs on CUDA; since 4.7 its wheels
need nothing else of CUDA (no cuDNN: its convolutions are its own). A managed home fetches cuBLAS
once, on the first speech model chosen in GPU mode, from NVIDIA's own wheel on PyPI (a zip
archive), and keeps only the libraries out of it: ``nvidia/cublas/lib/*.so*`` on Linux,
``nvidia/cublas/bin/*.dll`` on Windows. The version is the one CTranslate2's release builds link
(12.8), which a CUDA 12 driver runs through minor-version compatibility.
"""

from __future__ import annotations

import dataclasses
from pathlib import PurePosixPath
from typing import Optional, Sequence

from omnia_infer.devices.host import Host
from omnia_infer.managed.pins.asset import PinnedAsset

_PYPI = "https://files.pythonhosted.org/packages"


@dataclasses.dataclass(frozen=True)
class CudaLibs:
    """The pinned CUDA libraries for one OS and architecture."""

    system: str
    arch: str
    #: Wheels (zip archives) the libraries are taken out of.
    wheels: tuple[PinnedAsset, ...]
    #: Names the folder they are unpacked into: a new pin is a new folder.
    tag: str = "cublas-12.8.4.1"

    @property
    def size(self) -> int:
        return sum(wheel.size for wheel in self.wheels)

    @staticmethod
    def wanted(member: str) -> bool:
        """Whether a wheel's ``member`` is one of the libraries kept: a shared library in an
        ``nvidia/<package>/lib`` or ``bin`` folder."""
        parts = PurePosixPath(member).parts
        if len(parts) != 4 or parts[0] != "nvidia" or parts[2] not in ("lib", "bin"):
            return False
        name = parts[3]
        return name.endswith(".dll") or ".so" in name


#: Every set of CUDA libraries a managed install may fetch.
PINNED_CUDA_LIBS: tuple[CudaLibs, ...] = (
    CudaLibs("linux", "x86_64", (PinnedAsset(
        f"{_PYPI}/dc/61/e24b560ab2e2eaeb3c839129175fb330dfcfc29e5203196e5541a4c44682/"
        "nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl", 594346921,
        "8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142"),)),
    CudaLibs("windows", "x86_64", (PinnedAsset(
        f"{_PYPI}/70/61/7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd58f817f3d0f642df20c3/"
        "nvidia_cublas_cu12-12.8.4.1-py3-none-win_amd64.whl", 567544208,
        "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af"),)),
)


class CudaLibsPins:
    """The pinned CUDA libraries, looked up by host."""

    def __init__(self, pins: Sequence[CudaLibs] = PINNED_CUDA_LIBS) -> None:
        self._pins = tuple(pins)

    def find(self, host: Host) -> Optional[CudaLibs]:
        return next((p for p in self._pins if (p.system, p.arch) == (host.system, host.arch)),
                    None)
