"""``LlamaCppBuilds``: unpacking a fetched :class:`~omnia_infer.inference.engines.requirements.
BinaryRequirement` (a llama.cpp release archive) into place.

The pin data itself (URL, size, SHA-256, where the binary sits once unpacked) lives with the
engine that declared it (``engines/text/llamacpp.py``'s ``PlatformBuild.plan``) — this class is
only the mechanics every binary engine shares: unpack, find the binary, make it executable.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from omnia_infer.install.binaries.llama_server_check import EngineUnusable
from omnia_infer.install.fetch.archive import Archive


class LlamaCppBuilds:
    @staticmethod
    def install(binary_path: str, archive: Path, dest: Path) -> Path:
        """Unpack ``archive`` (already fetched and verified) into ``dest``; the runnable
        binary's own path, made executable.

        Raises:
            EngineUnusable: the unpacked archive has no file at ``binary_path``.
        """
        Archive(archive).unpack(dest)
        binary = dest / binary_path
        if not binary.is_file():
            raise EngineUnusable(f"the unpacked build has no {binary_path}")
        if os.name != "nt":
            mode = binary.stat().st_mode
            binary.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return binary
