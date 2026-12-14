"""``scripts/build_wheels.py`` (D41): our wheels are rebuilt with a fixed timestamp and compared
with their manifest rows; ``--write`` sets a row's size and sha256 and nothing else."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("build_wheels", ROOT / "scripts/build_wheels.py")
build_wheels = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build_wheels)

MANIFEST = build_wheels.Manifest.read(build_wheels.MANIFEST)


def test_every_one_of_our_wheels_is_built_from_a_folder_with_a_pyproject():
    rows = build_wheels.WheelBuilder().rows(MANIFEST)

    assert {row.id for row in rows} == {"omnia-kernels", "omnia-ext-mlx", "omnia-ext-vllm"}
    assert all((ROOT / row.source / "pyproject.toml").is_file() for row in rows)
    assert all(row.filename.startswith(row.package + "-") for row in rows)


def test_compare_says_what_differs(tmp_path):
    row = MANIFEST.entry("wheel:omnia-kernels")
    wheel = tmp_path / row.filename
    wheel.write_bytes(b"other bytes")

    found = build_wheels.WheelBuilder.compare(row, wheel)

    assert found == {"entry": "wheel:omnia-kernels", "size": 11,
                     "sha256": hashlib.sha256(b"other bytes").hexdigest(),
                     "manifest_size": row.size, "manifest_sha256": row.sha256}


def test_updated_rewrites_only_the_named_row():
    text = build_wheels.MANIFEST.read_text(encoding="utf-8")
    row = MANIFEST.entry("wheel:omnia-ext-mlx")

    updated = build_wheels.WheelBuilder.updated(text, "omnia-ext-mlx", 7, "b" * 64)

    after = build_wheels.Manifest.parse(updated)
    assert (after.entry("wheel:omnia-ext-mlx").size,
            after.entry("wheel:omnia-ext-mlx").sha256) == (7, "b" * 64)
    assert after.entry("wheel:omnia-kernels") == MANIFEST.entry("wheel:omnia-kernels")
    assert len(updated.splitlines()) == len(text.splitlines())
    assert row.size != 7


def test_the_build_time_is_fixed():
    assert build_wheels.WheelBuilder.SOURCE_DATE_EPOCH == 1796083200
