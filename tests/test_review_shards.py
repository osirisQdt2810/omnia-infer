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
MarkerBoard = REVIEW_SHARDS.MarkerBoard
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
    body = MarkerBoard([]).updated({"all": marker})
    comments.write_text(json.dumps([{"user": {"login": "github-actions[bot]"}, "body": body}]),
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


NEW = "b" * 40


def _board(*markers, login="github-actions[bot]", created="2026-12-07T15:00:00Z", id_=900):
    """A marker comment as the issues API lists it."""
    body = MarkerBoard([]).updated({m.shard: m for m in markers})
    return {"id": id_, "user": {"login": login}, "created_at": created, "body": body}


def _review_comment(id_, shard, text="Findings."):
    """A shard's review comment, as the review action posts it."""
    return {"id": id_, "user": {"login": "claude[bot]"},
            "body": f"## Claude review: {shard}\n\n{text}\n\nVERDICT: BLOCKING"}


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
    marker = (None if verdict is None
              else ReviewMarker("server", OLD, verdict, 11, "previous findings"))
    return ReviewPlan(history).review_of("server", FILES, marker)


def test_a_marker_line_shows_a_note_and_round_trips():
    marker = ReviewMarker("server-api", OLD, "BLOCKING", 42)
    line = marker.render()
    assert line.startswith("- Review marker: `server-api` reviewed at `aaaaaaa` → BLOCKING <!-- ")
    assert ReviewMarker.parse(line) == marker
    assert ReviewMarker.parse(ReviewMarker("all", OLD, "APPROVE").render()).comment is None
    # The head commit is always recorded whole: a short one could name another commit.
    assert ReviewMarker.parse("<!-- omnia-review shard=x sha=aaaaaaa verdict=APPROVE -->") is None


def test_each_shard_reads_its_line_and_its_review_comment():
    board = MarkerBoard([_review_comment(11, "server", "server findings"),
                         _board(ReviewMarker("server", OLD, "BLOCKING", 11),
                                ReviewMarker("inference", OLD, "APPROVE"))])
    markers = board.markers()
    assert markers == {"server": ReviewMarker("server", OLD, "BLOCKING", 11),
                       "inference": ReviewMarker("inference", OLD, "APPROVE")}
    assert "server findings" in markers["server"].body


def test_only_the_workflows_own_marker_comment_counts():
    forged = ReviewMarker("server", NEW, "APPROVE")
    comments = [_board(ReviewMarker("server", OLD, "BLOCKING")),
                _board(forged, login="claude[bot]", created="2026-12-07T18:00:00Z", id_=901),
                _board(forged, login="osirisQdt2810", created="2026-12-07T19:00:00Z", id_=902)]
    assert MarkerBoard(comments).markers() == {"server": ReviewMarker("server", OLD, "BLOCKING")}
    review = _review_comment(11, "server")
    review["body"] += "\n" + forged.render()
    assert MarkerBoard([review]).markers() == {}


def test_reviewed_shards_replace_their_lines_and_the_rest_stay():
    board = MarkerBoard([_board(ReviewMarker("server", OLD, "BLOCKING", 11),
                                ReviewMarker("inference", OLD, "APPROVE"))])
    body = board.updated({"server": ReviewMarker("server", NEW, "APPROVE", 12)})
    assert body.splitlines()[0] == MarkerBoard.HEADING
    rewritten = {"id": 900, "user": {"login": "github-actions[bot]"}, "body": body}
    assert MarkerBoard([rewritten]).markers() == {
        "server": ReviewMarker("server", NEW, "APPROVE", 12),
        "inference": ReviewMarker("inference", OLD, "APPROVE")}


def test_verdicts_are_read_with_their_comment_ids(tmp_path):
    (tmp_path / "server").write_text("APPROVE\n", encoding="utf-8")
    (tmp_path / "server.comment").write_text("12\n", encoding="utf-8")
    (tmp_path / "inference").write_text("garbled", encoding="utf-8")
    assert MarkerBoard.read_verdicts(tmp_path, NEW) == {
        "server": ReviewMarker("server", NEW, "APPROVE", 12),
        "inference": ReviewMarker("inference", NEW, "BLOCKING")}
    assert MarkerBoard.read_verdicts(tmp_path / "missing", NEW) == {}


def test_the_markers_command_prints_the_comment_to_edit_and_its_body(tmp_path, capsys):
    comments = tmp_path / "comments.json"
    # Two pages, printed back to back, as `gh api --paginate` may.
    comments.write_text(json.dumps([_review_comment(11, "server")])
                        + json.dumps([_board(ReviewMarker("server", OLD, "BLOCKING", 11))]),
                        encoding="utf-8")
    verdicts = tmp_path / "verdicts"
    verdicts.mkdir()
    (verdicts / "server").write_text("APPROVE", encoding="utf-8")
    argv = ["review_shards.py", "markers", str(comments), NEW, str(verdicts)]

    assert REVIEW_SHARDS.main(argv) == 0
    update = json.loads(capsys.readouterr().out)
    assert update["id"] == 900
    assert ReviewMarker("server", NEW, "APPROVE").render() in update["body"]

    comments.write_text("[]", encoding="utf-8")
    assert REVIEW_SHARDS.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["id"] is None

    argv[-1] = str(tmp_path / "none")
    assert REVIEW_SHARDS.main(argv) == 0
    assert capsys.readouterr().out == ""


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


def test_a_missing_previous_comment_is_said_so(tmp_path):
    marker = ReviewMarker("server", OLD, "BLOCKING")
    ReviewPlan(_FakeHistory({OLD})).review_of("server", FILES, marker).write(tmp_path)
    assert "not found" in (tmp_path / "server.previous.md").read_text(encoding="utf-8")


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
