"""Used by: kokoro, sentence_onnx.

``PinnedFiles``: verify a model's weights are the exact pinned bytes before loading them.

Ported from Omnia's ``kokoro_server.AssetStore``/``speech_server.ModelStore`` (ADR-029): a
worker never trusts a byte count alone — weights are fetched by the gateway's own
``library/install/fetch/pinned.py`` before a worker is ever started, so this class only checks
what is already on disk matches its pin, atomically removing a mismatch so a stale half-write is
never mistaken for the real thing.

Holds: ``AssetError``, ``PinnedFiles``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


class AssetError(Exception):
    """A pinned file is missing or does not match its pin; the message names it."""


class PinnedFiles:
    """Checks ``filename -> (size, sha256)`` pins against files already on disk under ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def verify(self, files: dict) -> None:
        """Raises :class:`AssetError` naming the first file that is missing or mismatched,
        deleting it (so the next fetch attempt starts clean rather than re-verifying garbage)."""
        for filename, (size, sha256) in files.items():
            path = self.root / filename
            if not path.is_file():
                raise AssetError(f"{filename} is not present; it should have been fetched "
                                 "before this model was started")
            if path.stat().st_size != size or self._sha256(path) != sha256:
                path.unlink(missing_ok=True)
                raise AssetError(f"{filename} did not match its pinned size and checksum and "
                                 "was removed")

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
