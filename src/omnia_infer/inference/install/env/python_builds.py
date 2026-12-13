"""``StandalonePythonPins``: pinned ``python-build-standalone`` CPython builds, per platform.

Moved server-side from Omnia's ``core/runtime/native_runtime/standalone_python.py`` (ADR-051):
``EnvBuilder`` provisions an engine's venv from one of these when no host interpreter in its
range is found. ONE pin cannot serve every engine (vllm/kokoro's own locks are 3.12;
diffusers/faster_whisper/piper/sentence_onnx's are 3.13, mlx's and mlx_whisper's are 3.13 too),
so this pins one build per MINOR version instead — :meth:`StandalonePythonPins.best_for` picks
whichever satisfies a given :class:`~omnia_infer.inference.engines.requirements.PythonRequirement`.

One pinned release, one archive per (minor version, platform), each by exact byte count and
SHA-256 read from that release's own published ``SHA256SUMS``, never invented: the
``[[python]]`` rows of ``deploy/deps/manifest.toml``, generated into ``engines/pins.py`` (D39).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Optional
from urllib.parse import unquote

from omnia_infer.inference.catalog import PinnedAsset
from omnia_infer.inference.engines.pins import PYTHON_BUILDS

if TYPE_CHECKING:
    from omnia_infer.inference.engines.requirements import PythonRequirement

#: ``{(major, minor): (full patch version, {target triple: (url, byte count, SHA-256)})}``.
_PINS = PYTHON_BUILDS

#: ``(os, arch)`` (this module's own spelling, matching ``environment.Platform``) → its triple.
_TRIPLES: dict[tuple[str, str], str] = {
    ("macos", "arm64"): "aarch64-apple-darwin",
    ("macos", "x86_64"): "x86_64-apple-darwin",
    ("windows", "x86_64"): "x86_64-pc-windows-msvc",
    ("linux", "x86_64"): "x86_64-unknown-linux-gnu",
    ("linux", "arm64"): "aarch64-unknown-linux-gnu",
}

#: Every "install_only" archive holds exactly one top-level directory with this name.
ARCHIVE_ROOT = "python"


@dataclasses.dataclass(frozen=True)
class StandalonePythonPins:
    def minor_versions(self) -> tuple[tuple[int, int], ...]:
        """Every pinned minor version, newest first."""
        return tuple(sorted(_PINS, reverse=True))

    def best_for(self, requirement: "PythonRequirement") -> Optional[tuple[int, int]]:
        """The newest pinned minor version satisfying ``requirement``; None if none does."""
        return next((minor for minor in self.minor_versions()
                    if requirement.satisfied_by((minor[0], minor[1]))), None)

    def version_string(self, minor: tuple[int, int]) -> str:
        """``minor``'s own full patch version (e.g. ``"3.13.18"`` for ``(3, 13)``)."""
        return _PINS[minor][0]

    def archive_for(self, minor: tuple[int, int], os_name: str, arch: str
                    ) -> Optional[PinnedAsset]:
        triple = _TRIPLES.get((os_name, arch))
        pinned = _PINS.get(minor)
        if triple is None or pinned is None:
            return None
        archive = pinned[1].get(triple)
        if archive is None:
            return None
        url, size, sha256 = archive
        return PinnedAsset(url, size, sha256, unquote(url.rsplit("/", 1)[-1]))
