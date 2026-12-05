"""How each failure ends a setup job: its code, and its message."""

from __future__ import annotations

import pytest

from omnia_infer.config import ConfigError
from omnia_infer.managed import DiskFull, FetchError
from omnia_infer.server.setup import JobState, LoadFailed, SetupRunner


@pytest.mark.parametrize("exc, state, expected", [
    (DiskFull(10, 1), JobState.FETCHING, "disk_full"),
    (FetchError("404"), JobState.FETCHING, "fetch_failed"),
    (OSError(30, "Read-only file system"), JobState.APPLYING, "apply_failed"),
    (ConfigError("bad"), JobState.APPLYING, "apply_failed"),
    (LoadFailed("m did not start"), JobState.LOADING, "load_failed"),
    (RuntimeError("boom"), JobState.LOADING, "failed"),
])
def test_each_failure_has_its_code(exc, state, expected):
    assert SetupRunner._failure(exc, state)[1] == expected


def test_a_download_error_without_words_is_named_by_its_type_and_others_keep_theirs():
    assert SetupRunner._failure(FetchError(), JobState.FETCHING) == ("FetchError", "fetch_failed")
    assert SetupRunner._failure(RuntimeError("boom"), JobState.LOADING) == (
        "RuntimeError: boom", "failed")
