"""Used by: kokoro, piper, wav2vec2_onnx.

``EspeakDataPath``: a short path to espeak-ng's data, for the engines that phonemize with it."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional


class EspeakDataPath:
    """espeak-ng keeps its data folder's path in a fixed buffer and truncates a longer one (at
    159 characters on macOS), then fails to find ``phontab``: an engine env inside a real home
    (Omnia's add-on folder on a Mac runs to about 185) is past that. ``short()`` hands espeak a
    copy of the folder (about 20 MB) under a short, per-user, stable root instead. A copy, not a
    link: phonemizer resolves the path it is given, which would undo a link."""

    #: The longest data path handed to espeak-ng: its buffer, less room for the file names it
    #: appends.
    MAX_CHARS = 150

    def __init__(self, root: Optional[Path] = None) -> None:
        # Windows' temp folder is already the user's own; a POSIX /tmp is shared.
        owner = f"-{os.getuid()}" if hasattr(os, "getuid") else ""
        self.root = root or Path(tempfile.gettempdir()) / f"omnia-espeak{owner}"

    def short(self, data_dir: Path) -> Path:
        """``data_dir`` itself when it is short enough, else its copy under the root — or
        ``data_dir`` when the root cannot be used safely (a link, or someone else's folder)."""
        data_dir = Path(data_dir).resolve()
        if len(str(data_dir)) < self.MAX_CHARS:
            return data_dir
        copy = staging = None
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not self._owned():
                return data_dir
            # Keyed by the folder's path and when it was made: a rebuilt env gets a fresh copy.
            key = f"{data_dir}|{data_dir.stat().st_mtime_ns}"
            copy = self.root.resolve() / hashlib.sha256(key.encode()).hexdigest()[:12]
            if not copy.is_dir():
                staging = copy.with_name(f"{copy.name}.{os.getpid()}")
                shutil.rmtree(staging, ignore_errors=True)
                shutil.copytree(data_dir, staging)
                os.replace(staging, copy)
        except OSError:  # another worker finished the same copy first, or the disk refused
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            return copy if copy is not None and copy.is_dir() else data_dir
        return copy

    def _owned(self) -> bool:
        """The root is this user's own folder, not a link or someone else's: what is in it is
        then what this class put there."""
        if self.root.is_symlink():
            return False
        return not hasattr(os, "getuid") or self.root.lstat().st_uid == os.getuid()
