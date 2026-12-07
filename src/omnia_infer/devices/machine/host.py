"""This machine as a managed install names it: its OS, its architecture, what the pinned builds
for it need from its drivers, and (on Linux) the C and C++ runtime its programs load.

Holds: ``CRuntime``, ``Host``.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import platform
import re
from pathlib import Path
from typing import Optional

#: The operating systems by the names the capability report uses.
_SYSTEMS = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}
#: One name per architecture, whatever the OS calls it.
_ARCHES = {"amd64": "x86_64", "x86_64": "x86_64", "x64": "x86_64", "arm64": "arm64",
           "aarch64": "arm64"}
#: Where a Linux distribution keeps its own libstdc++, the one a program loads unless told
#: otherwise: Debian and Ubuntu's multiarch folders first, then Fedora's and the rest.
_LIBSTDCXX_DIRS = ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/lib/aarch64-linux-gnu",
                   "/usr/lib/aarch64-linux-gnu", "/usr/lib64", "/lib64", "/usr/lib", "/lib")
_GLIBCXX = re.compile(rb"GLIBCXX_(\d+(?:\.\d+)+)")


def _version(text: str) -> Optional[tuple[int, ...]]:
    """``"2.35"`` as ``(2, 35)``; None for anything else."""
    if not re.fullmatch(r"\d+(\.\d+)+", text):
        return None
    return tuple(int(part) for part in text.split("."))


@dataclasses.dataclass(frozen=True)
class CRuntime:
    """The C and C++ runtime a Linux machine's programs load: glibc's version, and the newest
    ``GLIBCXX_`` symbol version its libstdc++ provides. None for what is not known (another OS,
    a musl distribution, a libstdc++ not where distributions keep it): unknown is never a reason
    to refuse a build, only to try it."""

    glibc: Optional[tuple[int, ...]] = None
    glibcxx: Optional[tuple[int, ...]] = None

    @classmethod
    def current(cls) -> CRuntime:
        """This machine's, read once per process: neither changes while it runs."""
        return _current_runtime()

    @staticmethod
    def read_glibc() -> Optional[tuple[int, ...]]:
        try:
            said = os.confstr("CS_GNU_LIBC_VERSION") or ""  # "glibc 2.35"
        except (AttributeError, ValueError, OSError):  # no such name here (macOS, Windows)
            said = ""
        parts = said.split()
        if len(parts) == 2 and parts[0] == "glibc":
            return _version(parts[1])
        name, version = platform.libc_ver()
        return _version(version) if name == "glibc" else None

    @staticmethod
    def read_glibcxx(dirs: tuple[str, ...] = _LIBSTDCXX_DIRS) -> Optional[tuple[int, ...]]:
        """The newest ``GLIBCXX_`` version in the first ``libstdc++.so.6`` of ``dirs``."""
        for folder in dirs:
            library = Path(folder) / "libstdc++.so.6"
            try:
                data = library.read_bytes()
            except OSError:
                continue
            found = [_version(v.decode()) for v in _GLIBCXX.findall(data)]
            return max((v for v in found if v), default=None)
        return None


@functools.lru_cache(maxsize=1)
def _current_runtime() -> CRuntime:
    return CRuntime(CRuntime.read_glibc(), CRuntime.read_glibcxx())


@dataclasses.dataclass(frozen=True)
class Host:
    """This machine as a managed install sees it, and what its pinned builds need."""

    #: ``windows``, ``macos`` or ``linux`` (another system: its own name, lower case).
    system: str
    #: ``x86_64`` or ``arm64`` (another architecture: its own name, lower case).
    arch: str
    #: The CUDA version the pinned CUDA build for this host needs; None where none is pinned.
    cuda_needed: Optional[tuple[int, int]] = None
    #: The C and C++ runtime its programs load (Linux); unknown elsewhere.
    runtime: CRuntime = CRuntime()

    @classmethod
    def current(cls, cuda_needed: Optional[tuple[int, int]] = None) -> Host:
        system = _SYSTEMS.get(platform.system(), platform.system().lower())
        machine = platform.machine().lower()
        return cls(system=system, arch=_ARCHES.get(machine, machine), cuda_needed=cuda_needed,
                   runtime=CRuntime.current() if system == "linux" else CRuntime())
