"""An espeak-ng data folder too deep for espeak-ng, and the short root it is copied under."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from omnia_infer.engines.worker.assets.espeak import EspeakDataPath


def long_data_dir(tmp_path: Path) -> Path:
    """An espeak-ng-data folder as deep as an engine env in a real macOS home (~190 chars, and
    no deeper: Windows refuses a path past 260)."""
    base = tmp_path.resolve()
    tail = Path("site-packages") / "espeakng_loader" / "espeak-ng-data"
    padding = max(1, 190 - len(str(base / tail)) - 2)
    data = base / ("a" * (padding // 2)) / ("b" * (padding - padding // 2)) / tail
    data.mkdir(parents=True)
    (data / "phontab").write_bytes(b"phonemes")
    assert len(str(data)) > 185
    return data


@pytest.fixture
def default_root():
    """The real default root (the user's temp folder); only what the test adds is removed, so
    a worker running on this machine keeps its own link."""
    paths = EspeakDataPath()
    before = set(paths.root.iterdir()) if paths.root.is_dir() else set()
    yield paths
    for added in (set(paths.root.iterdir()) if paths.root.is_dir() else set()) - before:
        if added.is_symlink():
            added.unlink()
        else:
            shutil.rmtree(added, ignore_errors=True)
