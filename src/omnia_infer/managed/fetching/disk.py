"""Whether the disk has room for a fetch, asked before anything is downloaded.

A download that runs the disk full fails part-way, after minutes, with an operating-system error
that names neither the fetch nor the room it needed. Asked first, the answer is immediate and
says both: ``not enough disk space: need 2.6 GB, have 1.1 GB``.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Iterable

from omnia_infer.managed.fetching.fetch import FetchError
from omnia_infer.managed.pins import PinnedAsset

#: Headroom over what a fetch takes: a disk filled to the last byte is a broken machine.
HEADROOM = 1.10
#: What an archive takes while it is unpacked: itself, and what it unpacks to (taken as twice
#: its size, which every pinned archive stays under).
ARCHIVE_FACTOR = 3


class DiskFull(FetchError):
    """The disk has no room for the fetch. Nothing was downloaded."""

    def __init__(self, needed: int, free: int) -> None:
        super().__init__(f"not enough disk space: need {DiskSpace.human(needed)}, "
                         f"have {DiskSpace.human(free)}")
        self.needed = needed
        self.free = free


class DiskSpace:
    """The free space where a home is, and the check a fetch makes against it."""

    def __init__(self, free: Callable[[Path], int] | None = None) -> None:
        self._free = free or (lambda path: shutil.disk_usage(path).free)

    def free(self, root: Path) -> int:
        """Bytes free on the disk ``root`` is (or will be) on."""
        path = Path(root)
        while not path.exists() and path.parent != path:
            path = path.parent
        return self._free(path)

    def require(self, root: Path, needed: int) -> None:
        """Refuse a fetch of ``needed`` bytes into ``root`` that the disk has no room for.

        Raises:
            DiskFull: free space is under ``needed`` plus the headroom.
        """
        if needed <= 0:
            return
        free = self.free(root)
        wanted = int(needed * HEADROOM)
        if free < wanted:
            raise DiskFull(wanted, free)

    @staticmethod
    def unpacked(archives: Iterable[PinnedAsset]) -> int:
        """Bytes ``archives`` take while they are downloaded and unpacked."""
        return sum(asset.size for asset in archives) * ARCHIVE_FACTOR

    @staticmethod
    def human(size: int) -> str:
        """``size`` bytes as a person reads it: ``1.1 GB``, ``640 MB``."""
        if size >= 1_000_000_000:
            return f"{size / 1_000_000_000:.1f} GB"
        return f"{max(size, 0) / 1_000_000:.0f} MB"
