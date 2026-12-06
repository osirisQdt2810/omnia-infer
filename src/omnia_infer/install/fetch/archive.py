"""Unpacking a fetched archive without letting it write anywhere but where it is unpacked.

Every member must land inside the destination: no absolute paths, no ``..``, no link that points
out of it, nothing but files, folders and links. A tar is also unpacked through Python's own
``data`` filter where the interpreter has it. Moved unchanged from 0.5's
``managed/fetching/archive.py``.
"""

from __future__ import annotations

import os
import tarfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath


class UnsafeArchive(RuntimeError):
    """A member would land outside the destination, or is not a plain file, folder or link."""


def _inside(dest: Path, name: str) -> Path:
    if PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute() or \
            PureWindowsPath(name).drive:
        raise UnsafeArchive(f"{name!r} is an absolute path")
    target = (dest / name).resolve()
    if target != dest and dest not in target.parents:
        raise UnsafeArchive(f"{name!r} would land outside the folder it is unpacked in")
    return target


class Archive:
    """A fetched ``.zip`` or ``.tar.gz``."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def unpack(self, dest: Path) -> None:
        """Unpack into ``dest``, which it creates.

        Raises:
            UnsafeArchive: before anything is written, when any member is unsafe.
        """
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        dest = dest.resolve()
        if self.path.name.endswith(".zip"):
            self._unzip(dest)
        else:
            self._untar(dest)

    def _unzip(self, dest: Path) -> None:
        with zipfile.ZipFile(self.path) as bundle:
            for name in bundle.namelist():
                _inside(dest, name)
            bundle.extractall(dest)

    def _untar(self, dest: Path) -> None:
        with tarfile.open(self.path, "r:*") as bundle:
            members = bundle.getmembers()
            for member in members:
                _inside(dest, member.name)
                if not (member.isfile() or member.isdir() or member.issym()):
                    raise UnsafeArchive(f"{member.name!r} is not a file, folder or link")
                if member.issym():
                    _inside(dest, os.path.join(os.path.dirname(member.name), member.linkname))
            if hasattr(tarfile, "data_filter"):
                bundle.extractall(dest, members=members, filter="data")
            else:  # pragma: no cover - interpreters before the filter's backport
                bundle.extractall(dest, members=members)
