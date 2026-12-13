"""``StandalonePythonPins``: pinned ``python-build-standalone`` CPython builds, per platform.

Moved server-side from Omnia's ``core/runtime/native_runtime/standalone_python.py`` (ADR-051):
``EnvBuilder`` provisions an engine's venv from one of these when no host interpreter in its
range is found. ONE pin cannot serve every engine (vllm/kokoro's own locks are 3.12;
diffusers/faster_whisper/piper/sentence_onnx's are 3.13, mlx's and mlx_whisper's are 3.13 too),
so this pins one build per MINOR version instead — :meth:`StandalonePythonPins.best_for` picks
whichever satisfies a given :class:`~omnia_infer.inference.engines.requirements.PythonRequirement`.

One pinned release (python-build-standalone 20261201), one archive per (minor version,
platform), each by exact byte count and SHA-256 — read from that release's own published
``SHA256SUMS`` (https://github.com/astral-sh/python-build-standalone/releases/download/
20261201/SHA256SUMS), never invented.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Optional

from omnia_infer.inference.catalog import PinnedAsset

if TYPE_CHECKING:
    from omnia_infer.inference.engines.requirements import PythonRequirement

RELEASE = "20261201"
_DOWNLOAD_BASE = ("https://github.com/astral-sh/python-build-standalone/releases/download/"
                 + RELEASE)

#: ``{(major, minor): (full patch version, {target triple: (byte count, SHA-256)})}``, this
#: release's own ``SHA256SUMS``, one entry per pinned minor version.
_PINS: dict[tuple[int, int], tuple[str, dict[str, tuple[int, str]]]] = {
    (3, 12): ("3.12.16", {
        "aarch64-apple-darwin": (25406868,
                                 "0e261d16dc690890b864c7e4895dd353b2b90d53177822ad3c16c5949e1417c2"),
        "x86_64-apple-darwin": (25125251,
                               "5f511089f588c511ed3c26bbbc1de5047dcbead229d2a715160f4dd159c0180e"),
        "x86_64-pc-windows-msvc": (47528372,
                                   "67d952ecde2c1e0b8d1ccc2912944e44399a7b6d67e5d23184d63c8ae6e8f4fa"),
        "x86_64-unknown-linux-gnu": (68214832,
                                     "ed82eead6b80ced86c75b6c7ecaa204e2dc4cb5b780eea0475f68414595afe55"),
        "aarch64-unknown-linux-gnu": (53297029,
                                      "e1ce94941e27f99e4cdbabdfe5e82d05a35b76afbae977b8531d4afcd35b2566"),
    }),
    (3, 13): ("3.13.18", {
        "aarch64-apple-darwin": (25660261,
                                 "2b0c3a141c5af9ea19383ecfc42fd52158e9ef74cfdaf5a18050534436bf27b1"),
        "x86_64-apple-darwin": (25390122,
                               "2ed9f2af4634f6bf424ef4b0f931a8df5fca11c5f2bf102f1663b7c10dc5b423"),
        "x86_64-pc-windows-msvc": (48616498,
                                   "f8d22ea1ca7274e0f48910911c0082b5b0562b1dd254d1aafa56887a2b4eee10"),
        "x86_64-unknown-linux-gnu": (77344379,
                                     "74476ed07c13f985dec8d55715c71154c1b2e88c9bcd0ef3c3ed39e8e14fef0c"),
        "aarch64-unknown-linux-gnu": (59088217,
                                      "2607b2f0e8ba0147d54cd84ae1f046d5acaadf3f0450322fac9e03b35e87d283"),
    }),
}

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
        version_string, archives = pinned
        sized = archives.get(triple)
        if sized is None:
            return None
        size, sha256 = sized
        filename = f"cpython-{version_string}+{RELEASE}-{triple}-install_only.tar.gz"
        return PinnedAsset(f"{_DOWNLOAD_BASE}/{filename.replace('+', '%2B')}", size, sha256,
                          filename)
