"""What an engine needs installed, per mode — value objects, nothing that touches a venv.

    engine_folder()     an engine's name -> its folder, where its locks are too
    Requirement         the ABC: ``size_mib``, ``describe()``
    PipLockRequirement  a hashed lock file for (engine, platform, accelerator)
    BinaryRequirement   a pinned archive (a llama.cpp build)
    GpuLibsRequirement  cuBLAS/cudart wheels (CUDA only), shared by every CUDA engine
    ExtensionRequirement  one of our pinned wheels installed into the engine's venv (D41)
    PythonRequirement   the interpreter range the env needs
    InstallPlan         an ordered tuple of Requirements, and its total size
    PinnedBundle        one platform's release kit (``omnia-infer-<version>-<os>-<arch>.zip``):
                        its version and URL
    BundleMember        a file inside a kit (the native gateway worker, one of our wheels):
                        its path there, SHA-256 and size
"""

from __future__ import annotations

import abc
import dataclasses
from pathlib import Path, PurePosixPath
from typing import Optional

#: Bytes in one ``*_mib`` unit: the same 1,000,000 the catalog's sizes and the disk check use.
_MIB = 1_000_000


def _mib(size_bytes: int) -> int:
    """``size_bytes`` in whole ``*_mib`` units, rounded up: a size shown before a download
    never undersells it."""
    return -(-size_bytes // _MIB)


def engine_folder(name: str) -> str:
    """Where ``name``'s folder is inside the package: ``engines/<kind>/backends/<name>``.

    Raises:
        KeyError: no engine has a folder of that name.
    """
    here = Path(__file__).resolve().parents[1]
    found = next(here.glob(f"*/backends/{name}/engine.py"), None)
    if found is None:
        raise KeyError(f"no engine folder engines/*/backends/{name}/")
    return f"engines/{found.parent.relative_to(here).as_posix()}"


class Requirement(abc.ABC):
    """A value object: what is needed, never how to fetch it (that is ``install/``'s job)."""

    @property
    @abc.abstractmethod
    def size_mib(self) -> int:
        """What it downloads, for the size shown before Install/Prepare."""

    @abc.abstractmethod
    def describe(self) -> str:
        """One short, learner-facing line (the ⓘ on a Prepare step): "the runtime", "GPU
        libraries"; never an engine or package name (D6)."""


@dataclasses.dataclass(frozen=True)
class PipLockRequirement(Requirement):
    """A ``pip install --require-hashes --no-deps -r <lock>`` into the engine's own venv.

    ``engine``/``os``/``arch``/``accelerator`` are what
    :class:`~omnia_infer.library.install.env.LockSelector` resolves to a file in the engine's own
    ``locks/`` (:func:`engine_folder`); this value object carries only what the install plan needs
    to show and size.
    """

    engine: str
    os: str
    arch: str
    accelerator: str
    #: The lock's own total download size (pip's own report at generation time).
    download_mib: int

    @property
    def size_mib(self) -> int:
        return self.download_mib

    def describe(self) -> str:
        return "the runtime"


@dataclasses.dataclass(frozen=True)
class BinaryRequirement(Requirement):
    """One pinned archive (URL, size, SHA-256) unpacked into the engine's own folder — 0.5's
    ``LlamaCppBuild`` (``managed/pins/builds.py``), carried here as a value."""

    url: str
    sha256: str
    #: The archive's exact size in bytes, as pinned (the fetch verifies it).
    archive_bytes: int
    #: Where the runnable binary sits once unpacked (relative to the unpack root).
    binary_path: str

    @property
    def size_mib(self) -> int:
        return _mib(self.archive_bytes)

    def describe(self) -> str:
        return "the runtime"


@dataclasses.dataclass(frozen=True)
class GpuLibsRequirement(Requirement):
    #: The folder name under ``bin/cuda/`` this set of wheels unpacks into (e.g. "12.8").
    version: str
    #: The pinned wheel (a zip archive) the libraries are taken out of.
    url: str
    sha256: str
    #: The wheel's exact size in bytes, as pinned (the fetch verifies it).
    wheel_bytes: int

    @property
    def size_mib(self) -> int:
        return _mib(self.wheel_bytes)

    def describe(self) -> str:
        return "GPU libraries"


@dataclasses.dataclass(frozen=True)
class PinnedBundle:
    """One platform's release kit (``[[bundle]]``, D39): the zip a release publishes per
    platform, holding omnia-infer's wheel and that platform's native files. It has no SHA-256
    of its own (it holds the wheel these pins are generated into): each member taken from it
    is verified instead (``BundleMember``)."""

    #: The omnia-infer release it is published at.
    version: str
    url: str

    @property
    def name(self) -> str:
        """Its file name, the URL's last part."""
        return self.url.split("?")[0].rsplit("/", 1)[-1]


@dataclasses.dataclass(frozen=True)
class BundleMember:
    """A file of ours inside a release kit, pinned by its path there, SHA-256 and size: built
    reproducibly, so they are known before the release publishes it. The gateway fetches the
    native worker this way, an engine install its extension wheels (``BundleFetcher``)."""

    bundle: PinnedBundle
    path: str
    sha256: str
    size: int

    @property
    def name(self) -> str:
        """Its file name, the path's last part (pip reads a wheel's)."""
        return PurePosixPath(self.path).name

    @property
    def version(self) -> str:
        """The omnia-infer release its kit is published at."""
        return self.bundle.version


@dataclasses.dataclass(frozen=True)
class ExtensionRequirement(Requirement):
    """One of our own wheels (``omnia-kernels``, an engine's extension), a member of its
    platform's release kit pinned by size and SHA-256, installed into the engine's venv after
    its lock (``--no-deps``, ``--require-hashes``); a model switches it on through its catalog
    ``extensions`` (D41)."""

    #: The distribution's name (``omnia-ext-mlx``).
    package: str
    member: BundleMember

    @property
    def sha256(self) -> str:
        return self.member.sha256

    @property
    def size_mib(self) -> int:
        return _mib(self.member.size)

    @property
    def filename(self) -> str:
        """The wheel's file name (pip reads it)."""
        return self.member.name

    def describe(self) -> str:
        return "runtime add-ons"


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
