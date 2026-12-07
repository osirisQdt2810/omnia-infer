#!/usr/bin/env python3
"""Split a PR's changed files into the shards the Claude review reviews in parallel.

    python scripts/ci/review_shards.py changed-files.txt shard-dir/ [comments.json]

One reviewer over a very large diff finds a few blockers and stops: a 297-file Omnia PR took
seven review rounds, each surfacing 1-3 different blockers. A small PR stays ONE shard ("all"); a
large one is split by area so each reviewer has a slice it can read file by file.

Reads one path per line, writes ``shard-dir/<shard>.txt`` (one path per line) for every non-empty
shard, and prints on stdout the JSON the workflow reads::

    {"shards": [every shard], "review": [the shards Claude reviews], "modes": {shard: mode}}

The review is INCREMENTAL. Each shard comment ends with a hidden marker the workflow appends::

    <!-- omnia-review shard=<shard> sha=<head sha reviewed> verdict=<APPROVE|BLOCKING> -->

Given the PR's comments (``gh api --paginate`` output), each shard's newest marker decides its
mode (:class:`ReviewPlan`, from the git history of the current directory):

- ``carried``: the marker approved and none of the shard's files changed since its commit. No
  Claude run; the verdict is APPROVE, carried from that commit.
- ``delta``: some shard files changed since, or the marker was BLOCKING (a blocked shard always
  runs again). ``<shard>.delta.txt`` lists the changed files, ``<shard>.previous.md`` holds the
  previous comment whose findings the reviewer re-checks.
- ``full``: no marker, or its commit is no longer an ancestor of HEAD (a force-push or a rebase
  dropped it). Without comments every shard is ``full``.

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
    """One shard's review: which commit it reviewed, its verdict, and the comment it closes.

    A marker counts only when a bot wrote the comment (a person could type one into any
    comment), the comment's first line is that shard's heading, and the marker is its last line:
    a marker the reviewer quoted mid-comment is not one.
    """

    shard: str
    sha: str
    verdict: str
    #: The whole comment the marker ends: the previous findings a delta review re-checks.
    body: str = field(default="", compare=False, repr=False)

    #: The logins whose comments count. Both are GitHub Apps: the review action posts as
    #: ``claude[bot]``, ``gh`` with the workflow token as ``github-actions[bot]``. No person can
    #: hold a login with brackets in it.
    BOTS = frozenset({"claude[bot]", "github-actions[bot]"})

    #: The first line of a shard's comment, as the review prompt asks for it.
    HEADING = "## Claude review: {shard}"

    PATTERN = re.compile(
        r"<!-- omnia-review shard=(?P<shard>[\w.-]+) sha=(?P<sha>[0-9a-f]{7,40})"
        r" verdict=(?P<verdict>APPROVE|BLOCKING) -->"
    )

    def render(self) -> str:
        """The marker line, exactly as the workflow appends it."""
        return f"<!-- omnia-review shard={self.shard} sha={self.sha} verdict={self.verdict} -->"

    @classmethod
    def parse(cls, comment: Mapping[str, Any]) -> ReviewMarker | None:
        """The marker ``comment`` ends with, or None when it carries no valid one."""
        user = comment.get("user") or {}
        if user.get("login") not in cls.BOTS:
            return None
        body = str(comment.get("body") or "")
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        if not lines:
            return None
        found = cls.PATTERN.fullmatch(lines[-1])
        if found is None or lines[0] != cls.HEADING.format(shard=found["shard"]):
            return None
        return cls(found["shard"], found["sha"], found["verdict"], body)

    @classmethod
    def newest(cls, comments: Iterable[Mapping[str, Any]]) -> dict[str, ReviewMarker]:
        """``{shard: marker}`` from the most recently created marked comment per shard."""
        ordered = sorted(comments, key=lambda comment: str(comment.get("created_at") or ""))
        markers: dict[str, ReviewMarker] = {}
        for comment in ordered:
            marker = cls.parse(comment)
            if marker is not None:
                markers[marker.shard] = marker
        return markers

    @staticmethod
    def load_comments(text: str) -> list[dict[str, Any]]:
        """The comment objects in ``text``: what ``gh api --paginate`` printed.

        Paginated output can be one JSON array per page, printed back to back (``[...][...]``),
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
                return comments
            value, index = decoder.raw_decode(text, index)
            items = value if isinstance(value, list) else [value]
            comments.extend(item for item in items if isinstance(item, dict))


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
        (directory / f"{self.shard}.previous.md").write_text(self.marker.body, encoding="utf-8")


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


def main(argv: list[str]) -> int:
    """Split the file list in ``argv[1]`` into ``argv[2]``; print the shards and their modes."""
    if len(argv) not in (3, 4):
        print(__doc__, file=sys.stderr)
        return 2
    paths = Path(argv[1]).read_text(encoding="utf-8").splitlines()
    shards = ReviewShards.partition(paths)
    directory = Path(argv[2])
    ReviewShards.write(shards, directory)
    markers: dict[str, ReviewMarker] = {}
    if len(argv) == 4:
        text = Path(argv[3]).read_text(encoding="utf-8")
        markers = ReviewMarker.newest(ReviewMarker.load_comments(text))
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
