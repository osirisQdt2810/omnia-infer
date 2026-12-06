"""``PipLockRequirement``: a hashed lock file for one (engine, platform, accelerator)."""

from __future__ import annotations

import dataclasses

from omnia_infer.engines.requirements.requirement import Requirement


@dataclasses.dataclass(frozen=True)
class PipLockRequirement(Requirement):
    """A ``pip install --require-hashes --no-deps -r <lock>`` into the engine's own venv.

    ``engine``/``os``/``arch``/``accelerator`` are what :class:`~omnia_infer.install.LockSelector`
    resolves to a path under ``engines/locks/``; this value object carries only what the
    install plan needs to show and size, never the path itself (that is a filesystem concern of
    ``install/``, which ``engines/`` never touches).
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
