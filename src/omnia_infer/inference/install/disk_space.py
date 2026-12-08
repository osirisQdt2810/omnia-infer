"""Whether the disk has room for a fetch, asked before anything is downloaded; and what a
folder takes, so a removal says what it freed.

A download that runs the disk full fails part-way, after minutes, with an operating-system error
that names neither the fetch nor the room it needed. Asked first, the answer is immediate and
says both: ``not enough disk space: need 2.6 GB, have 1.1 GB``. Moved from 0.5's
``managed/fetching/disk.py``.

Holds: ``DiskFullError``, ``DiskSpace``.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Iterable, Optional

from omnia_infer.inference.catalog import PinnedAsset
from omnia_infer.inference.install.fetch.pinned import FetchError

#: Headroom over what a fetch takes: a disk filled to the last byte is a broken machine.
HEADROOM = 1.10
#: What an archive takes while it is unpacked: itself, and what it unpacks to.
ARCHIVE_FACTOR = 3


class DiskFullError(FetchError):
    """The disk has no room for the fetch. Nothing was downloaded."""

    def __init__(self, needed: int, free: int) -> None:
        super().__init__(f"not enough disk space: need {DiskSpace.human(needed)}, "
                         f"have {DiskSpace.human(free)}")
        self.needed = needed
        self.free = free


class DiskSpace:
    """The free space where a home is, and the check a job makes against it."""

    def __init__(self, free: Optional[Callable[[Path], int]] = None) -> None:
        self._free = free or (lambda path: shutil.disk_usage(path).free)

    def free(self, root: Path) -> int:
        path = Path(root)
        while not path.exists() and path.parent != path:
            path = path.parent
        return self._free(path)

    def require(self, root: Path, needed: int) -> None:
        """Refuse a job of ``needed`` bytes into ``root`` that the disk has no room for.

        Raises:
            DiskFullError: free space is under ``needed`` plus the headroom.
        """
        if needed <= 0:
            return
        free = self.free(root)
        wanted = int(needed * HEADROOM)
        if free < wanted:
            raise DiskFullError(wanted, free)

    @staticmethod
    def used(folder: Path) -> int:
        """Bytes every file under ``folder`` takes (0 when there is no such folder): what
        deleting it frees."""
        total = 0
        for path in Path(folder).rglob("*"):
            try:
                if path.is_file() and not path.is_symlink():
                    total += path.stat().st_size
            except OSError:
                continue
        return total

    @staticmethod
    def unpacked(archives: Iterable[PinnedAsset]) -> int:
        return sum(asset.size for asset in archives) * ARCHIVE_FACTOR

    @staticmethod
    def human(size: int) -> str:
        if size >= 1_000_000_000:
            return f"{size / 1_000_000_000:.1f} GB"
        return f"{max(size, 0) / 1_000_000:.0f} MB"
