"""Unpacking a fetched archive without letting it write anywhere but where it is unpacked.

Every member must land inside the destination: no absolute paths, no ``..``, no link that points
out of it, nothing but files, folders and links. A tar is also unpacked through Python's own
``data`` filter where the interpreter has it. Moved unchanged from 0.5's
``managed/fetching/archive.py``.

Holds: ``UnsafeArchive``, ``Archive``.
"""

from __future__ import annotations

import os
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath


class UnsafeArchive(RuntimeError):
    """A member would land outside the destination, or is not a plain file, folder or link."""


def _data_filter_is_sound(version: tuple = sys.version_info[:3]) -> bool:
    """Whether this interpreter's ``data`` filter resolves a symlink's target correctly.

    The filter as first backported (3.10.12, 3.11.4, and 3.12 before its release) resolved a
    relative link against the archive root instead of the link's own folder (CPython
    gh-107845), so it refuses valid links such as python-build-standalone's
    ``share/terminfo/1/1178 -> ../a/adm1178``. Fixed in 3.10.13, 3.11.5 and 3.12.0. Anything
    older than 3.10 reads as unsound only because this package requires 3.10 or newer, never as
    a claim about it.
    """
    fixed = {(3, 10): 13, (3, 11): 5}
    minor = tuple(version[:2])
    if minor in fixed:
        return version[2] >= fixed[minor]
    return minor >= (3, 12)


def _owner_free_tar_filter(member: tarfile.TarInfo, dest_path: str) -> tarfile.TarInfo:
    """``tar`` filter plus the one thing ``data`` adds that the checks in ``_untar`` do not: no
    owner from the archive, so an install run as root never takes the archive's uid/gid."""
    member = tarfile.tar_filter(member, dest_path)
    return member.replace(uid=None, gid=None, uname=None, gname=None, deep=False)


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
            if hasattr(tarfile, "data_filter") and _data_filter_is_sound():
                bundle.extractall(dest, members=members, filter="data")
            elif hasattr(tarfile, "tar_filter"):
                # Every member was checked above (inside the destination, links included, nothing
                # but files, folders and links); the owner is dropped as ``data`` would.
                bundle.extractall(dest, members=members, filter=_owner_free_tar_filter)
            else:  # pragma: no cover - interpreters before the filter's backport
                bundle.extractall(dest, members=members)
