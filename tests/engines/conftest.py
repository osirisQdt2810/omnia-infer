"""An espeak-ng data folder too deep for espeak-ng, and the short root it is copied under."""

from __future__ import annotations

import shutil
import tempfile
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
def default_root(monkeypatch):
    """The default root, in a temp folder of this test's own (its name as short as the user's):
    another run of these tests, or a worker on this machine, may be making its copy in that one."""
    monkeypatch.setattr(tempfile, "tempdir", tempfile.mkdtemp(prefix="oi"))
    yield EspeakDataPath()
    shutil.rmtree(tempfile.tempdir, ignore_errors=True)
