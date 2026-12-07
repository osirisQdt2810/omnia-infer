"""``DiskSpace``: a job that will not fit is refused before any download starts."""

from __future__ import annotations

import pytest

from omnia_infer.inference.install.disk_space import DiskFullError, DiskSpace


def test_require_raises_before_anything_is_fetched(tmp_path):
    space = DiskSpace(free=lambda path: 100_000_000)  # 100 MB free
    with pytest.raises(DiskFullError, match="need"):
        space.require(tmp_path, needed=1_000_000_000)  # 1 GB needed


def test_require_is_silent_when_there_is_room(tmp_path):
    space = DiskSpace(free=lambda path: 10_000_000_000)
    space.require(tmp_path, needed=1_000_000_000)  # does not raise


def test_zero_or_negative_needs_nothing():
    space = DiskSpace(free=lambda path: 0)
    space.require("/nonexistent", needed=0)
    space.require("/nonexistent", needed=-5)


def test_human_sizes():
    assert DiskSpace.human(1_500_000_000) == "1.5 GB"
    assert DiskSpace.human(640_000_000) == "640 MB"
