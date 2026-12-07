#!/usr/bin/env python3
"""Split a PR's changed files into the shards the Claude review reviews in parallel.

    python scripts/ci/review_shards.py changed-files.txt shard-dir/ [comments.json]

One reviewer over a very large diff finds a few blockers and stops: a 297-file Omnia PR took
seven review rounds, each surfacing 1-3 different blockers. A small PR stays ONE shard ("all"); a
large one is split by area so each reviewer has a slice it can read file by file.

Reads one path per line, writes ``shard-dir/<shard>.txt`` (one path per line) for every non-empty
shard, and prints on stdout the JSON the workflow reads::

    {"shards": [every shard], "review": [the shards Claude reviews], "modes": {shard: mode}}

The review is INCREMENTAL. ONE marker comment per PR (:class:`MarkerBoard`), posted and edited
in place by the "Claude review" job as ``github-actions[bot]``, holds a :class:`ReviewMarker`
line per shard: the head commit its last review read and the verdict. Given the PR's comments
(``gh api --paginate`` output), each shard's line decides its mode (:class:`ReviewPlan`, from
the git history of the current directory):

- ``carried``: the marker approved and none of the shard's files changed since its commit. No
  Claude run; the verdict is APPROVE, carried from that commit.
- ``delta``: some shard files changed since, or the marker was BLOCKING (a blocked shard always
  runs again). ``<shard>.delta.txt`` lists the changed files, ``<shard>.previous.md`` holds the
  previous review comment whose findings the reviewer re-checks.
- ``full``: no marker, or its commit is no longer an ancestor of HEAD (a force-push or a rebase
  dropped it). Without comments every shard is ``full``.

The "Claude review" job writes the marker comment's new body with::

    python scripts/ci/review_shards.py markers comments.json <head sha> verdicts/

The shards are always split from the WHOLE PR file list, so the set stays stable from push to
push. Shard sizes and modes go to stderr. Stdlib only: CI runs it straight after checkout,
before anything is installed.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class ReviewShards:
    """The area table, and a changed-file list partitioned by it."""

    #: More changed files than this and the review is sharded by area.
    THRESHOLD = 60

    #: The one shard a small PR gets.
    SINGLE = "all"

    #: (shard, path prefixes). FIRST match wins, so the order matters. A source area takes its
    #: mirrored tests too (tests/ mirrors src/omnia_infer/): code and its tests are reviewed
    #: together. Every ``src/omnia_infer`` path the specific areas do not claim (the package
    #: root: cli, ``__main__``) lands in ``core-devices``.
    AREAS: tuple[tuple[str, tuple[str, ...]], ...] = (
        # The engines and the HTTP API get their own shards: that keeps every shard under ~80
        # files even when a PR touches all of inference or all of the server.
        ("inference-engines", ("src/omnia_infer/inference/engines/",
                               "tests/inference/engines/")),
        ("inference", ("src/omnia_infer/inference/", "tests/inference/")),
        ("server-api", ("src/omnia_infer/server/api/", "tests/server/api/")),
        ("server", ("src/omnia_infer/server/", "tests/server/")),
        ("workers-client", ("src/omnia_infer/workers/", "src/omnia_infer/client/",
                            "tests/workers/", "tests/client/")),
        ("core-devices", ("src/omnia_infer/core/", "src/omnia_infer/devices/",
                          "src/omnia_infer/", "tests/core/", "tests/devices/")),
    )

    #: Everything no area claims: the repo-level tests (architecture, cli, ...), docs/,
    #: scripts/, deploy/, configs/, .github/, ...
    REST = "tests-docs-rest"

    @classmethod
    def names(cls) -> tuple[str, ...]:
        """Every area's shard name in table order, the catch-all last."""
        return (*(name for name, _ in cls.AREAS), cls.REST)

    @classmethod
    def area_of(cls, path: str) -> str:
        """The shard that owns ``path``: the first area with a matching prefix."""
        for name, prefixes in cls.AREAS:
            if path.startswith(prefixes):
                return name
        return cls.REST

    @classmethod
    def partition(cls, paths: Iterable[str]) -> dict[str, list[str]]:
        """``{shard: files}`` for the changed ``paths``, empty shards dropped.

        Blank lines and duplicates are ignored. Up to :attr:`THRESHOLD` files stay one
        :attr:`SINGLE` shard -- always present, even for an empty diff, so the matrix is never
        empty. Above it, each file goes to exactly one area shard, in table order.
        """
        files = list(dict.fromkeys(p.strip() for p in paths if p.strip()))
        if len(files) <= cls.THRESHOLD:
            return {cls.SINGLE: files}
        shards: dict[str, list[str]] = {name: [] for name in cls.names()}
        for path in files:
            shards[cls.area_of(path)].append(path)
        return {name: members for name, members in shards.items() if members}

    @staticmethod
    def write(shards: dict[str, list[str]], directory: Path) -> None:
        """Write each shard's files to ``directory/<shard>.txt``, one path per line."""
        directory.mkdir(parents=True, exist_ok=True)
        for name, members in shards.items():
            text = "".join(f"{path}\n" for path in members)
            (directory / f"{name}.txt").write_text(text, encoding="utf-8")


@dataclass(frozen=True)
class ReviewMarker:
    """One shard's line in the marker comment: the commit its last review read, the verdict.

    A visible note, and hidden in an HTML comment what the next run machine-reads::

        - Review marker: `server` reviewed at `8e02f5d` → APPROVE <!-- omnia-review
          shard=server sha=<full head sha> verdict=APPROVE comment=<review comment id> -->

    (one line in the comment; wrapped here).
    """

    shard: str
    sha: str
    verdict: str
    #: The id of the shard's review comment (posted by the review action), when it was found.
    comment: int | None = None
    #: That comment's text: the previous findings a delta review re-checks.
    body: str = field(default="", compare=False, repr=False)

    PATTERN = re.compile(
        r"<!-- omnia-review shard=(?P<shard>[\w.-]+) sha=(?P<sha>[0-9a-f]{40})"
        r" verdict=(?P<verdict>APPROVE|BLOCKING)(?: comment=(?P<comment>\d+))? -->"
    )

    def render(self) -> str:
        """The marker's line in the marker comment."""
        hidden = f"shard={self.shard} sha={self.sha} verdict={self.verdict}"
        if self.comment is not None:
            hidden += f" comment={self.comment}"
        return (f"- Review marker: `{self.shard}` reviewed at `{self.sha[:7]}` → {self.verdict}"
                f" <!-- omnia-review {hidden} -->")

    @classmethod
    def parse(cls, line: str) -> ReviewMarker | None:
        """The marker hidden in ``line``, or None when it holds none."""
        found = cls.PATTERN.search(line)
        if found is None:
            return None
        comment = int(found["comment"]) if found["comment"] else None
        return cls(found["shard"], found["sha"], found["verdict"], comment)


class MarkerBoard:
    """The PR's ONE marker comment: each shard's last review, kept up to date by the workflow.

    The "Claude review" job posts it once as ``github-actions[bot]`` and edits it in place after
    every run, one :class:`ReviewMarker` line per shard. A single writer (the aggregate job,
    after every shard finished) means the parallel shard jobs never race to edit it. Only that
    author's comment counts: a person, or the review action posting as ``claude[bot]``, could
    type a marker into any other comment.
    """

    #: The only author whose marker comment counts: the workflow's own token.
    AUTHOR = "github-actions[bot]"

    #: The marker comment's first line.
    HEADING = "## Claude review markers"

    INTRO = ("Each shard's last Claude review: the head commit it read and its verdict. The next"
             " push reviews only what changed since. Kept by CI; do not edit.")

    def __init__(self, comments: list[dict[str, Any]]) -> None:
        self._comments = comments

    @classmethod
    def from_text(cls, text: str) -> MarkerBoard:
        """The board for what ``gh api --paginate`` printed.

        Paginated output may be one JSON array per page, printed back to back (``[...][...]``),
        which no single ``json.loads`` accepts; this reads every value in turn and flattens the
        arrays.
        """
        decoder = json.JSONDecoder()
        comments: list[dict[str, Any]] = []
        index = 0
        while True:
            while index < len(text) and text[index].isspace():
                index += 1
            if index >= len(text):
                return cls(comments)
            value, index = decoder.raw_decode(text, index)
            items = value if isinstance(value, list) else [value]
            comments.extend(item for item in items if isinstance(item, dict))

    def comment(self) -> dict[str, Any] | None:
        """The marker comment: the newest by :attr:`AUTHOR` under :attr:`HEADING`."""
        found = None
        for comment in sorted(self._comments, key=lambda c: str(c.get("created_at") or "")):
            user = comment.get("user") or {}
            lines = str(comment.get("body") or "").strip().splitlines()
            if user.get("login") == self.AUTHOR and lines and lines[0].strip() == self.HEADING:
                found = comment
        return found

    def markers(self) -> dict[str, ReviewMarker]:
        """``{shard: marker}``, each with the text of the review comment it names."""
        board = self.comment()
        if board is None:
            return {}
        bodies = {c.get("id"): str(c.get("body") or "") for c in self._comments}
        markers: dict[str, ReviewMarker] = {}
        for line in str(board.get("body") or "").splitlines():
            marker = ReviewMarker.parse(line)
            if marker is not None:
                markers[marker.shard] = ReviewMarker(marker.shard, marker.sha, marker.verdict,
                                                     marker.comment,
                                                     bodies.get(marker.comment, ""))
        return markers

    def updated(self, reviewed: Mapping[str, ReviewMarker]) -> str:
        """The marker comment's body with the ``reviewed`` shards' lines replaced."""
        markers = {**self.markers(), **reviewed}
        lines = [markers[shard].render() for shard in sorted(markers)]
        return "\n".join([self.HEADING, "", self.INTRO, "", *lines]) + "\n"

    @staticmethod
    def read_verdicts(directory: Path, sha: str) -> dict[str, ReviewMarker]:
        """A marker for every shard verdict in ``directory``, all reviewed at ``sha``.

        ``<shard>`` holds the verdict (anything but APPROVE is BLOCKING, as the gate reads it),
        ``<shard>.comment`` the id of its review comment.
        """
        reviewed: dict[str, ReviewMarker] = {}
        if not directory.is_dir():
            return reviewed
        for path in sorted(directory.iterdir()):
            if path.suffix or not path.is_file():
                continue
            verdict = path.read_text(encoding="utf-8").strip()
            verdict = verdict if verdict == "APPROVE" else "BLOCKING"
            id_file = path.with_name(f"{path.name}.comment")
            raw = id_file.read_text(encoding="utf-8").strip() if id_file.is_file() else ""
            reviewed[path.name] = ReviewMarker(path.name, sha, verdict,
                                               int(raw) if raw.isdigit() else None)
        return reviewed


class History(Protocol):
    """What the plan asks of the repository's history (a fake in the tests)."""

    def is_ancestor(self, sha: str) -> bool:
        """Whether ``sha`` is an ancestor of (or is) HEAD."""

    def changed_since(self, sha: str) -> set[str]:
        """The paths that differ between ``sha`` and HEAD."""


class GitHistory:
    """:class:`History` read from the git checkout at ``root`` (it needs the full history)."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=self._root, capture_output=True, text=True,
                              check=False)

    def is_ancestor(self, sha: str) -> bool:
        """Whether ``sha`` is HEAD or behind it; False for a commit git does not know."""
        return self._git("merge-base", "--is-ancestor", sha, "HEAD").returncode == 0

    def changed_since(self, sha: str) -> set[str]:
        """The paths ``git diff --name-only <sha> HEAD`` lists; RuntimeError when git fails."""
        done = self._git("diff", "--name-only", sha, "HEAD")
        if done.returncode != 0:
            raise RuntimeError(f"git diff {sha} HEAD failed: {done.stderr.strip()}")
        return {line.strip() for line in done.stdout.splitlines() if line.strip()}


@dataclass(frozen=True)
class ShardReview:
    """One shard's mode, the files its reviewer must read, and the marker it builds on."""

    shard: str
    mode: str
    #: ``full``: every shard file; ``delta``: those changed since the marker; ``carried``: none.
    files: tuple[str, ...]
    marker: ReviewMarker | None = None

    def as_json(self) -> dict[str, Any]:
        """The mode as the workflow reads it from the scope job's outputs."""
        entry: dict[str, Any] = {"mode": self.mode, "files": len(self.files)}
        if self.marker is not None and self.mode != ReviewPlan.FULL:
            entry["sha"] = self.marker.sha
            entry["previous"] = self.marker.verdict
        if self.mode == ReviewPlan.CARRIED and self.marker is not None:
            entry["reason"] = f"carried from {self.marker.sha}"
        return entry

    def write(self, directory: Path) -> None:
        """Write a delta review's inputs (``.delta.txt``, ``.previous.md``) beside the shard's."""
        if self.mode != ReviewPlan.DELTA or self.marker is None:
            return
        directory.mkdir(parents=True, exist_ok=True)
        text = "".join(f"{path}\n" for path in self.files)
        (directory / f"{self.shard}.delta.txt").write_text(text, encoding="utf-8")
        previous = self.marker.body or "(The previous review comment was not found.)\n"
        (directory / f"{self.shard}.previous.md").write_text(previous, encoding="utf-8")


class ReviewPlan:
    """Each shard's mode from its newest marker and what changed since."""

    CARRIED = "carried"
    DELTA = "delta"
    FULL = "full"

    def __init__(self, history: History) -> None:
        self._history = history

    def review_of(self, shard: str, files: list[str], marker: ReviewMarker | None) -> ShardReview:
        """The review ``shard`` (whose PR files are ``files``) needs after ``marker``."""
        if marker is None or not self._history.is_ancestor(marker.sha):
            return ShardReview(shard, self.FULL, tuple(files))
        try:
            changed = self._history.changed_since(marker.sha)
        except RuntimeError:
            return ShardReview(shard, self.FULL, tuple(files))
        delta = tuple(path for path in files if path in changed)
        if marker.verdict == "APPROVE" and not delta:
            return ShardReview(shard, self.CARRIED, (), marker)
        return ShardReview(shard, self.DELTA, delta, marker)

    def plan(self, shards: Mapping[str, list[str]],
             markers: Mapping[str, ReviewMarker]) -> dict[str, ShardReview]:
        """``{shard: review}`` for every shard, in the shards' order."""
        return {name: self.review_of(name, files, markers.get(name))
                for name, files in shards.items()}


def markers_main(argv: list[str]) -> int:
    """``markers comments.json <head sha> verdicts/``: the marker comment's new body.

    Prints ``{"id": <marker comment id or null>, "body": <new body>}``, or nothing when no shard
    was reviewed in this run.
    """
    if len(argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    board = MarkerBoard.from_text(Path(argv[2]).read_text(encoding="utf-8"))
    reviewed = MarkerBoard.read_verdicts(Path(argv[4]), argv[3])
    if not reviewed:
        return 0
    existing = board.comment()
    print(json.dumps({"id": existing and existing.get("id"), "body": board.updated(reviewed)}))
    return 0


def main(argv: list[str]) -> int:
    """Split the file list in ``argv[1]`` into ``argv[2]``; print the shards and their modes."""
    if len(argv) > 1 and argv[1] == "markers":
        return markers_main(argv)
    if len(argv) not in (3, 4):
        print(__doc__, file=sys.stderr)
        return 2
    paths = Path(argv[1]).read_text(encoding="utf-8").splitlines()
    shards = ReviewShards.partition(paths)
    directory = Path(argv[2])
    ReviewShards.write(shards, directory)
    markers: dict[str, ReviewMarker] = {}
    if len(argv) == 4:
        markers = MarkerBoard.from_text(Path(argv[3]).read_text(encoding="utf-8")).markers()
    reviews = ReviewPlan(GitHistory(Path.cwd())).plan(shards, markers)
    for name, review in reviews.items():
        review.write(directory)
        print(f"{name}: {len(shards[name])} files, {review.mode} ({len(review.files)} to review)",
              file=sys.stderr)
    print(json.dumps({
        "shards": list(reviews),
        "review": [name for name, review in reviews.items() if review.mode != ReviewPlan.CARRIED],
        "modes": {name: review.as_json() for name, review in reviews.items()},
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
