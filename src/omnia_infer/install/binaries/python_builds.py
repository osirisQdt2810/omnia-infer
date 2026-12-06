"""``StandalonePythonPins``: a pinned ``python-build-standalone`` CPython, per platform.

Moved server-side from Omnia's ``core/runtime/native_runtime/standalone_python.py`` (ADR-051):
``EnvBuilder`` provisions an engine's venv from one of these when no host interpreter in its
range is found (kokoro caps below 3.13; the gateway may run 3.13). One pinned release, one
archive per platform, each by exact byte count and SHA-256.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from omnia_infer.catalog import PinnedAsset

#: CPython 3.12.16 from python-build-standalone release 20261201. Source:
#: https://github.com/astral-sh/python-build-standalone/releases/tag/20261201 — byte counts
#: from the GitHub release API, SHA-256 digests cross-checked against that release's own
#: SHA256SUMS file.
RELEASE = "20261201"
PYTHON_VERSION = "3.12.16"
_DOWNLOAD_BASE = ("https://github.com/astral-sh/python-build-standalone/releases/download/"
                 + RELEASE)

#: ``{target triple: (byte count, SHA-256)}`` of each platform's "install_only" archive.
_PINNED_ARCHIVES: dict[str, tuple[int, str]] = {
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
    @property
    def version_string(self) -> str:
        return PYTHON_VERSION

    def version(self) -> tuple[int, int, int]:
        major, minor, patch = (int(p) for p in PYTHON_VERSION.split("."))
        return major, minor, patch

    def archive_for(self, os_name: str, arch: str) -> Optional[PinnedAsset]:
        triple = _TRIPLES.get((os_name, arch))
        if triple is None:
            return None
        size, sha256 = _PINNED_ARCHIVES[triple]
        filename = f"cpython-{PYTHON_VERSION}+{RELEASE}-{triple}-install_only.tar.gz"
        return PinnedAsset(f"{_DOWNLOAD_BASE}/{filename.replace('+', '%2B')}", size, sha256,
                          filename)
