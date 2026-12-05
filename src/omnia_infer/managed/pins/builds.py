"""The prebuilt llama.cpp servers a managed install runs, pinned by release, size and SHA-256.

One release (:data:`TAG`) for every platform, so every machine runs the same server. The
release's asset list is the source of the names, sizes and digests below; a new release means
checking every row against its assets again, and each Linux row's ``glibc``/``glibcxx`` against
the newest ``GLIBC_``/``GLIBCXX_`` version any ELF file in its archive needs: llama.cpp builds
them on Ubuntu runners, and a build from a newer Ubuntu does not load on an older distribution.
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Sequence

from omnia_infer.devices.host import Host
from omnia_infer.managed.pins.asset import PinnedAsset

#: The llama.cpp release every pinned build comes from (llama.cpp 1.1.1).
TAG = "b12977"
_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"


@dataclasses.dataclass(frozen=True)
class LlamaCppBuild:
    """One prebuilt ``llama-server`` for one OS, architecture and backend."""

    system: str
    arch: str
    #: ``cpu``, ``metal``, ``cuda`` or ``vulkan``.
    backend: str
    archive: PinnedAsset
    #: Where ``llama-server`` is inside the unpacked archive.
    binary: str
    #: Unpacked beside it: the CUDA runtime, which the CUDA build does not carry itself.
    runtime: tuple[PinnedAsset, ...] = ()
    #: The CUDA version the build needs from the driver.
    cuda: Optional[tuple[int, int]] = None
    tag: str = TAG
    #: Folders, inside the unpacked build, of runtime libraries its server loads that are not
    #: beside it (Linux's CUDA runtime unpacks into a folder of its own).
    library_dirs: tuple[str, ...] = ()
    #: The glibc, and the libstdc++ ``GLIBCXX_`` version, the build's server and libraries need
    #: (Linux); None where nothing is needed of them.
    glibc: Optional[tuple[int, ...]] = None
    glibcxx: Optional[tuple[int, ...]] = None

    @property
    def assets(self) -> tuple[PinnedAsset, ...]:
        return (self.archive, *self.runtime)

    def runtime_shortfall(self, host: Host) -> str:
        """Why this build cannot load on ``host``'s C/C++ runtime, or "" when it can, or when
        what ``host`` has is not known (then only running it tells)."""
        have, need = host.runtime, []
        if self.glibc and have.glibc and have.glibc < self.glibc:
            need.append(("glibc", have.glibc, self.glibc))
        if self.glibcxx and have.glibcxx and have.glibcxx < self.glibcxx:
            need.append(("GLIBCXX", have.glibcxx, self.glibcxx))
        if not need:
            return ""

        def dotted(version: tuple[int, ...]) -> str:
            return ".".join(map(str, version))

        has = " and ".join(f"{name} {dotted(found)}" for name, found, _ in need)
        wants = " and ".join(f"{name} {dotted(wanted)}" for name, _, wanted in need)
        return (f"This Linux has {has}; the prebuilt llama.cpp {self.backend} build ({self.tag}) "
                f"needs {wants}. Use a llama-server you built (init --llamacpp-binary PATH) or a "
                "newer distribution.")


def _asset(name: str, size: int, sha256: str) -> PinnedAsset:
    return PinnedAsset(f"{_RELEASE}/{name}", size, sha256)


_MAC_ARM = _asset("llama-b12977-bin-macos-arm64.tar.gz", 17066377,
                  "3eca6041c3a4e1a42c56136c34b88c55f5dc52028b8947f3e688548de1d7b1c9")
_UNPACKED = "llama-b12977/llama-server"

#: Every build a managed install may fetch.
PINNED_BUILDS: tuple[LlamaCppBuild, ...] = (
    # Apple Silicon: one build, Metal compiled in; with no layers offloaded it runs on the CPU.
    LlamaCppBuild("macos", "arm64", "cpu", _MAC_ARM, _UNPACKED),
    LlamaCppBuild("macos", "arm64", "metal", _MAC_ARM, _UNPACKED),
    LlamaCppBuild("macos", "x86_64", "cpu", _asset(
        "llama-b12977-bin-macos-x64.tar.gz", 12780508,
        "3c8fd1a9910907f13bb47481499222bad2ad47d23772347cb1c16663ace83a0f"), _UNPACKED),
    # Loads on Ubuntu 22.04 (glibc 2.35, GLIBCXX_3.4.30) and newer, as the Vulkan build does.
    LlamaCppBuild("linux", "x86_64", "cpu", _asset(
        "llama-b12977-bin-ubuntu-x64.tar.gz", 23770604,
        "59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b"), _UNPACKED,
        glibc=(2, 34), glibcxx=(3, 4, 30)),
    # CUDA 12.8, with its runtime (cudart, cuBLAS) in a folder of its own beside the server.
    # It needs a CUDA 12.4 driver, not 12.8: CUDA's minor-version compatibility runs a 12.x
    # build on any 12.x driver for the GPUs it carries code for. Built on Ubuntu 24.04, unlike
    # the others: on 22.04 its libraries fail to load (GLIBC_2.38, GLIBCXX_3.4.32 not found).
    LlamaCppBuild("linux", "x86_64", "cuda", _asset(
        "llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz", 229754183,
        "894a5a682bf6dd95782b2f3225da8eb042ec99dc1d934b0d6d8ac1088a2b9ef9"), _UNPACKED,
        runtime=(_asset("cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz", 594373580,
                        "55bdcd57443b431f9397a7256dc9d292ceb9b001e452405be0d72662bc948964"),),
        cuda=(12, 4), library_dirs=("cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64",),
        glibc=(2, 38), glibcxx=(3, 4, 32)),
    LlamaCppBuild("linux", "x86_64", "vulkan", _asset(
        "llama-b12977-bin-ubuntu-vulkan-x64.tar.gz", 36505403,
        "0c594d3959fc30b3bec61f7a6a488552bc78d97f3793ebd9e96400a4c168381a"), _UNPACKED,
        glibc=(2, 34), glibcxx=(3, 4, 30)),
    LlamaCppBuild("windows", "x86_64", "cpu", _asset(
        "llama-b12977-bin-win-cpu-x64.zip", 25598865,
        "1c61e1b217253870cd32b1f8b066c8d9873776b30a3f26720f33468361dd78f8"), "llama-server.exe"),
    LlamaCppBuild("windows", "x86_64", "vulkan", _asset(
        "llama-b12977-bin-win-vulkan-x64.zip", 38599391,
        "7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f"), "llama-server.exe"),
    LlamaCppBuild("windows", "x86_64", "cuda", _asset(
        "llama-b12977-bin-win-cuda-12.4-x64.zip", 375547503,
        "0a95aeee1a1289fb88b982f40885d9a404a5d924d127c8f8b75e6242a24a9591"), "llama-server.exe",
        runtime=(_asset("cudart-llama-bin-win-cuda-12.4-x64.zip", 391443627,
                        "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"),),
        cuda=(12, 4)),
)


class LlamaCppBuilds:
    """The pinned builds, looked up by host and backend."""

    def __init__(self, builds: Sequence[LlamaCppBuild] = PINNED_BUILDS) -> None:
        self._builds = tuple(builds)

    def find(self, host: Host, backend: str) -> Optional[LlamaCppBuild]:
        return next((b for b in self._builds if (b.system, b.arch, b.backend)
                     == (host.system, host.arch, backend)), None)

    def backends(self, host: Host) -> list[str]:
        return [b.backend for b in self._builds if (b.system, b.arch) == (host.system, host.arch)]

    def cuda_needed(self, system: str, arch: str) -> Optional[tuple[int, int]]:
        """The CUDA version the pinned CUDA build for ``system``/``arch`` needs, if one is."""
        build = self.find(Host(system, arch), "cuda")
        return build.cuda if build else None

    def host(self) -> Host:
        """This machine, with what its pinned CUDA build needs."""
        bare = Host.current()
        return dataclasses.replace(bare, cuda_needed=self.cuda_needed(bare.system, bare.arch))
