"""The room a fetch takes, asked of the disk before anything is downloaded."""

from __future__ import annotations

import pytest

from omnia_infer.managed.fetching.disk import ARCHIVE_FACTOR, HEADROOM, DiskFull, DiskSpace
from omnia_infer.managed.pins import PinnedAsset


def test_a_fetch_needs_its_size_plus_the_headroom():
    disk = DiskSpace(lambda path: 1_100)
    disk.require("/home", 1_000)  # 1,100 free covers 1,000 with 10% headroom
    with pytest.raises(DiskFull) as full:
        DiskSpace(lambda path: 1_099).require("/home", 1_000)
    assert (full.value.needed, full.value.free) == (int(1_000 * HEADROOM), 1_099)


def test_nothing_to_fetch_needs_no_room():
    DiskSpace(lambda path: 0).require("/home", 0)


def test_an_archive_takes_itself_and_what_it_unpacks_to():
    archives = [PinnedAsset("https://x/a.tar.gz", 100, "0" * 64),
                PinnedAsset("https://x/b.zip", 50, "0" * 64)]
    assert DiskSpace.unpacked(archives) == 150 * ARCHIVE_FACTOR


@pytest.mark.parametrize("size, shown", [(18_600_000_000, "18.6 GB"), (1_000_000_000, "1.0 GB"),
                                         (999_499_999, "999 MB"), (0, "0 MB"), (-5, "0 MB")])
def test_sizes_read_as_a_person_reads_them(size, shown):
    assert DiskSpace.human(size) == shown


def test_the_message_names_both_sizes():
    assert str(DiskFull(2_600_000_000, 1_100_000_000)) == (
        "not enough disk space: need 2.6 GB, have 1.1 GB")
