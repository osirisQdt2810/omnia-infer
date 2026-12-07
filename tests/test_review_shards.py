"""``scripts/ci/review_shards.py`` splits a PR's changed files into the Claude review's shards.

The merge gate trusts that the shards together reviewed the whole diff, so the property that
matters most is that every changed file lands in exactly one shard: a dropped file is a file no
reviewer looked at, a duplicated one is two reviewers disagreeing about it."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest


def _load_review_shards():
    """``scripts/ci/review_shards.py``, loaded by path -- a CI tool, not a package under src/."""
    path = Path(__file__).resolve().parent.parent / "scripts" / "ci" / "review_shards.py"
    spec = importlib.util.spec_from_file_location("review_shards", path)
    module = importlib.util.module_from_spec(spec)
    # Registered first: a dataclass resolves its annotations through its module's entry.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


REVIEW_SHARDS = _load_review_shards()
ReviewShards = REVIEW_SHARDS.ReviewShards
ReviewMarker = REVIEW_SHARDS.ReviewMarker
ReviewPlan = REVIEW_SHARDS.ReviewPlan
GitHistory = REVIEW_SHARDS.GitHistory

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


def test_the_command_line_writes_one_file_per_shard_and_prints_the_plan(tmp_path, capsys):
    changed = tmp_path / "changed.txt"
    paths = _many(ReviewShards.THRESHOLD + 10)
    changed.write_text("\n".join(paths) + "\n", encoding="utf-8")
    out = tmp_path / "shards"

    assert REVIEW_SHARDS.main(["review_shards.py", str(changed), str(out)]) == 0

    plan = json.loads(capsys.readouterr().out)
    names = list(ReviewShards.names())
    # Without the PR's comments there is no marker: every shard is reviewed in full.
    assert plan["shards"] == plan["review"] == names
    assert {entry["mode"] for entry in plan["modes"].values()} == {"full"}
    written = [line for name in names
               for line in (out / f"{name}.txt").read_text(encoding="utf-8").splitlines()]
    assert sorted(written) == sorted(paths)


def test_the_command_line_lists_a_carried_shard_but_does_not_review_it(
        tmp_path, capsys, monkeypatch):
    changed = tmp_path / "changed.txt"
    changed.write_text("src/omnia_infer/cli.py\n", encoding="utf-8")
    marker = ReviewMarker("all", OLD, "APPROVE")
    comments = tmp_path / "comments.json"
    body = f"## Claude review: all\nok\nVERDICT: APPROVE\n{marker.render()}"
    comments.write_text(json.dumps([{"user": {"login": "claude[bot]"}, "body": body}]),
                        encoding="utf-8")
    monkeypatch.setattr(REVIEW_SHARDS, "GitHistory", lambda root: _FakeHistory({OLD}))

    argv = ["review_shards.py", str(changed), str(tmp_path / "s"), str(comments)]
    assert REVIEW_SHARDS.main(argv) == 0

    plan = json.loads(capsys.readouterr().out)
    assert (plan["shards"], plan["review"]) == (["all"], [])
    assert plan["modes"]["all"]["reason"] == f"carried from {OLD}"


def test_wrong_arguments_print_usage(capsys):
    assert REVIEW_SHARDS.main(["review_shards.py"]) == 2
    assert "review_shards.py changed-files.txt" in capsys.readouterr().err


# --- The incremental review: markers and each shard's mode ---------------------------------
#
# A ``carried`` shard is APPROVED with no Claude run, so it must be the narrowest case: an
# APPROVE marker by a bot, whose commit is still in the branch and none of whose shard files
# changed since. Everything else reruns: a BLOCKING marker always, a rewritten history in full.

OLD = "a" * 40
FILES = ["src/omnia_infer/server/app.py", "tests/server/test_app.py"]


def _comment(shard="server", verdict="APPROVE", *, login="claude[bot]",
             created="2026-12-07T15:00:00Z", sha=OLD, heading=None):
    """A shard comment as the issues API lists it, the marker appended as CI does."""
    title = heading if heading is not None else f"## Claude review: {shard}"
    # Exactly what the workflow's printf appends.
    marker = f"<!-- omnia-review shard={shard} sha={sha} verdict={verdict} -->"
    body = f"{title}\n\nFindings.\n\nVERDICT: {verdict}\n\n{marker}"
    return {"user": {"login": login}, "created_at": created, "body": body}


class _FakeHistory:
    """A history where ``ancestors`` are behind HEAD and ``changed`` differ since each."""

    def __init__(self, ancestors, changed=()):
        self.ancestors = set(ancestors)
        self.changed = set(changed)
        self.asked = []

    def is_ancestor(self, sha):
        return sha in self.ancestors

    def changed_since(self, sha):
        self.asked.append(sha)
        return self.changed


def _review(history, verdict):
    marker = None if verdict is None else ReviewMarker("server", OLD, verdict, "previous findings")
    return ReviewPlan(history).review_of("server", FILES, marker)


def test_a_bot_comment_with_its_marker_parses():
    marker = ReviewMarker.parse(_comment())
    assert marker == ReviewMarker("server", OLD, "APPROVE")
    assert "Findings." in marker.body


def test_a_marker_render_round_trips():
    marker = ReviewMarker("server-api", OLD, "BLOCKING")
    comment = {"user": {"login": "github-actions[bot]"},
               "body": f"## Claude review: server-api\nx\n{marker.render()}\n"}
    assert ReviewMarker.parse(comment) == marker


def test_only_bot_comments_carry_a_marker():
    assert ReviewMarker.parse(_comment(login="osirisQdt2810")) is None
    assert ReviewMarker.parse(_comment(login="claude")) is None
    comments = [_comment(verdict="BLOCKING", created="2026-12-07T15:00:00Z"),
                _comment(verdict="APPROVE", created="2026-12-07T18:00:00Z", login="someone")]
    assert ReviewMarker.newest(comments) == {"server": ReviewMarker("server", OLD, "BLOCKING")}


def test_a_marker_under_another_heading_or_mid_comment_is_ignored():
    assert ReviewMarker.parse(_comment(heading="## Claude review: inference")) is None
    comment = _comment()
    comment["body"] += "\nVERDICT: APPROVE"
    assert ReviewMarker.parse(comment) is None
    assert ReviewMarker.parse({"user": None, "body": None}) is None


def test_the_newest_marker_per_shard_wins():
    comments = [_comment(created="2026-12-07T18:00:00Z", sha="b" * 40),
                _comment(verdict="BLOCKING", created="2026-12-07T15:00:00Z")]
    assert ReviewMarker.newest(comments) == {"server": ReviewMarker("server", "b" * 40, "APPROVE")}


def test_paginated_comment_pages_are_flattened():
    pages = json.dumps([_comment("server")]) + "\n" + json.dumps([_comment("inference")]) + "\n"
    assert [c["body"].splitlines()[0] for c in ReviewMarker.load_comments(pages)] == [
        "## Claude review: server", "## Claude review: inference"]
    assert ReviewMarker.load_comments("") == []


def test_an_approved_shard_with_nothing_changed_is_carried():
    review = _review(_FakeHistory({OLD}, {"README.md"}), "APPROVE")
    assert (review.mode, review.files) == ("carried", ())
    assert review.as_json() == {"mode": "carried", "files": 0, "sha": OLD, "previous": "APPROVE",
                                "reason": f"carried from {OLD}"}


def test_an_approved_shard_with_a_changed_file_is_a_delta():
    review = _review(_FakeHistory({OLD}, {FILES[1], "README.md"}), "APPROVE")
    assert (review.mode, review.files) == ("delta", (FILES[1],))


def test_a_blocked_shard_with_nothing_changed_still_reruns_as_a_delta():
    review = _review(_FakeHistory({OLD}), "BLOCKING")
    assert (review.mode, review.files) == ("delta", ())


def test_no_marker_is_a_full_review():
    history = _FakeHistory({OLD})
    review = _review(history, None)
    assert (review.mode, review.files) == ("full", tuple(FILES))
    assert review.as_json() == {"mode": "full", "files": 2}
    assert history.asked == []


def test_a_marker_no_longer_in_the_branch_is_a_full_review():
    # A force-push or a rebase dropped the reviewed commit: "changed since" means nothing.
    history = _FakeHistory(set())
    assert _review(history, "APPROVE").mode == "full"
    assert history.asked == []


def test_a_failed_diff_is_a_full_review():
    class _Broken(_FakeHistory):
        def changed_since(self, sha):
            raise RuntimeError("bad object")

    assert _review(_Broken({OLD}), "APPROVE").mode == "full"


def test_a_delta_writes_its_files_and_the_previous_comment(tmp_path):
    _review(_FakeHistory({OLD}, {FILES[0]}), "BLOCKING").write(tmp_path)
    assert (tmp_path / "server.delta.txt").read_text(encoding="utf-8") == f"{FILES[0]}\n"
    assert (tmp_path / "server.previous.md").read_text(encoding="utf-8") == "previous findings"


@pytest.mark.parametrize("verdict", [None, "APPROVE"])
def test_other_modes_write_no_delta_inputs(tmp_path, verdict):
    _review(_FakeHistory({OLD}), verdict).write(tmp_path)
    assert list(tmp_path.iterdir()) == []


def _git(root, *args):
    done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root,
                          capture_output=True, text=True, check=True)
    return done.stdout.strip()


def _commit(root, name):
    (root / name).write_text(name, encoding="utf-8")
    _git(root, "add", name)
    _git(root, "commit", "-q", "-m", name)
    return _git(root, "rev-parse", "HEAD")


def test_git_history_follows_the_branch(tmp_path):
    _git(tmp_path, "init", "-q")
    first = _commit(tmp_path, "a.txt")
    reviewed = _commit(tmp_path, "b.txt")
    _commit(tmp_path, "c.txt")
    history = GitHistory(tmp_path)

    assert history.is_ancestor(reviewed)
    assert history.changed_since(reviewed) == {"c.txt"}

    # Rewrite history: the reviewed commit is no longer behind HEAD.
    _git(tmp_path, "reset", "-q", "--hard", first)
    _commit(tmp_path, "d.txt")
    assert not history.is_ancestor(reviewed)
    assert not history.is_ancestor("f" * 40)
    with pytest.raises(RuntimeError):
        history.changed_since("f" * 40)
