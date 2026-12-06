"""``BinaryRequirement``: a pinned, prebuilt archive (a llama.cpp release build)."""

from __future__ import annotations

import dataclasses

from omnia_infer.engines.requirements.requirement import Requirement


@dataclasses.dataclass(frozen=True)
class BinaryRequirement(Requirement):
    """One pinned archive (URL, size, SHA-256) unpacked into the engine's own folder — 0.5's
    ``LlamaCppBuild`` (``managed/pins/builds.py``), carried here as a value."""

    url: str
    sha256: str
    archive_mib: int
    #: Where the runnable binary sits once unpacked (relative to the unpack root).
    binary_path: str

    @property
    def size_mib(self) -> int:
        return self.archive_mib

    def describe(self) -> str:
        return "the runtime"
