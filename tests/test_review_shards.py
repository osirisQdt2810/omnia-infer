"""``scripts/ci/review_shards.py`` splits a PR's changed files into the Claude review's shards.

The merge gate trusts that the shards together reviewed the whole diff, so the property that
matters most is that every changed file lands in exactly one shard: a dropped file is a file no
reviewer looked at, a duplicated one is two reviewers disagreeing about it."""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest


def _load_review_shards():
    """``scripts/ci/review_shards.py``, loaded by path -- a CI tool, not a package under src/."""
    path = Path(__file__).resolve().parent.parent / "scripts" / "ci" / "review_shards.py"
    spec = importlib.util.spec_from_file_location("review_shards", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REVIEW_SHARDS = _load_review_shards()
ReviewShards = REVIEW_SHARDS.ReviewShards

#: One path per area, plus the awkward ones: the package root, a path that merely starts like
#: an area, and top-level files.
SAMPLE = (
    "src/omnia_infer/core/home/layout.py",
    "src/omnia_infer/devices/probe.py",
    "src/omnia_infer/cli.py",
    "src/omnia_infer/inference/engines/vllm.py",
    "src/omnia_infer/inference/catalog/models.py",
    "src/omnia_infer/server/api/routes.py",
    "src/omnia_infer/server/services/tokens.py",
    "src/omnia_infer/workers/tts/app.py",
    "src/omnia_infer/client/admin.py",
    "src/omnia_infer/serverX.py",
    "tests/server/test_auth.py",
    "docs/guidance/README.md",
    "scripts/ci/review_shards.py",
    "deploy/systemd/omnia-infer.service",
    ".github/workflows/pr-pipeline.yml",
    "pyproject.toml",
)


def _many(count):
    """``count`` distinct paths cycling through :data:`SAMPLE`'s areas."""
    return [f"{SAMPLE[i % len(SAMPLE)]}.{i}" for i in range(count)]


def test_a_small_pr_is_one_shard():
    paths = _many(ReviewShards.THRESHOLD)
    assert ReviewShards.partition(paths) == {ReviewShards.SINGLE: paths}


def test_an_empty_diff_still_yields_one_shard():
    assert ReviewShards.partition([]) == {ReviewShards.SINGLE: []}


def test_one_file_over_the_threshold_shards_by_area():
    shards = ReviewShards.partition(_many(ReviewShards.THRESHOLD + 1))
    assert ReviewShards.SINGLE not in shards
    assert set(shards) == set(ReviewShards.names())


def test_blank_lines_and_duplicates_do_not_count():
    paths = _many(ReviewShards.THRESHOLD)
    assert ReviewShards.partition(paths + paths + ["", "  "]) == {ReviewShards.SINGLE: paths}


@pytest.mark.parametrize(("path", "shard"), [
    ("src/omnia_infer/core/home/layout.py", "core-devices"),
    ("src/omnia_infer/devices/probe.py", "core-devices"),
    ("src/omnia_infer/cli.py", "core-devices"),
    ("src/omnia_infer/inference/engines/vllm.py", "inference-engines"),
    ("src/omnia_infer/inference/catalog/models.py", "inference"),
    ("src/omnia_infer/server/api/routes.py", "server-api"),
    ("src/omnia_infer/server/services/tokens.py", "server"),
    ("src/omnia_infer/workers/tts/app.py", "workers-client"),
    ("src/omnia_infer/client/admin.py", "workers-client"),
    ("tests/server/test_auth.py", "server"),
    ("tests/inference/engines/test_vllm.py", "inference-engines"),
    ("tests/inference/serving/test_pool.py", "inference"),
    ("tests/workers/tts/test_app.py", "workers-client"),
    ("tests/client/test_admin.py", "workers-client"),
    ("tests/core/home/test_layout.py", "core-devices"),
    ("tests/devices/test_probe.py", "core-devices"),
    ("tests/architecture/test_layers.py", "tests-docs-rest"),
    ("tests/test_cli.py", "tests-docs-rest"),
    ("docs/guidance/README.md", "tests-docs-rest"),
    ("src/omnia_infer_other/x.py", "tests-docs-rest"),
])
def test_a_path_lands_in_its_area(path, shard):
    assert ReviewShards.area_of(path) == shard


def test_every_file_lands_in_exactly_one_shard():
    paths = _many(len(SAMPLE) * 5)
    seen = Counter(p for members in ReviewShards.partition(paths).values() for p in members)
    assert set(seen) == set(paths)
    assert set(seen.values()) == {1}


def test_empty_shards_are_dropped():
    paths = [f"tests/test_{i}.py" for i in range(ReviewShards.THRESHOLD)]
    paths.append("src/omnia_infer/server/app.py")
    assert ReviewShards.partition(paths) == {
        "server": ["src/omnia_infer/server/app.py"],
        "tests-docs-rest": paths[:-1],
    }


def test_shards_keep_table_order():
    shards = ReviewShards.partition(reversed(_many(ReviewShards.THRESHOLD * 2)))
    assert list(shards) == list(ReviewShards.names())


def test_the_command_line_writes_one_file_per_shard_and_prints_the_matrix(tmp_path, capsys):
    changed = tmp_path / "changed.txt"
    paths = _many(ReviewShards.THRESHOLD + 10)
    changed.write_text("\n".join(paths) + "\n", encoding="utf-8")
    out = tmp_path / "shards"

    assert REVIEW_SHARDS.main(["review_shards.py", str(changed), str(out)]) == 0

    names = json.loads(capsys.readouterr().out)
    assert names == list(ReviewShards.names())
    written = [line for name in names
               for line in (out / f"{name}.txt").read_text(encoding="utf-8").splitlines()]
    assert sorted(written) == sorted(paths)


def test_wrong_arguments_print_usage(capsys):
    assert REVIEW_SHARDS.main(["review_shards.py"]) == 2
    assert "review_shards.py changed-files.txt" in capsys.readouterr().err
