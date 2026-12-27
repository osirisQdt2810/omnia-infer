"""Every engine lock under ``inference/engines/locks/`` has its ``[[lock]]`` row in
``deploy/deps/manifest.toml``, every row has its lock, and each lock's sha256 is its row's
``lock_sha256`` (D39): a lock is regenerated from its row (``scripts/deps/lock_engines.py``), never
edited alone."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.bootstrap.commands.tools.deps.manifest import LockRow, Manifest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "omnia_infer"
ROWS = {row.lock_path: row for row in Manifest.read(ROOT / Manifest.DEFAULT_PATH).locks()}
FILES = sorted(path.relative_to(PACKAGE).as_posix()
               for path in (PACKAGE / "inference/engines/locks").glob("*/*.txt"))


def test_every_lock_file_has_a_row():
    assert [path for path in FILES if path not in ROWS] == []


def test_every_row_has_its_lock_file():
    assert [path for path in ROWS if path not in FILES] == []


@pytest.mark.parametrize("path", FILES)
def test_a_lock_is_its_rows_sha256(path):
    row = ROWS.get(path)
    if row is None:
        pytest.skip("no row (reported above)")

    assert LockRow.digest((PACKAGE / path).read_bytes()) == row.lock_sha256, (
        f"{path} is not what its [[lock]] row records: regenerate it with "
        f"`python -m scripts.deps.lock_engines {row.engine}`, then `omnia-infer deps generate`")
