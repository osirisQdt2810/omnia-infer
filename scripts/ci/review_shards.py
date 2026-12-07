#!/usr/bin/env python3
"""Split a PR's changed files into the shards the Claude review reviews in parallel.

    python scripts/ci/review_shards.py changed-files.txt shard-dir/

One reviewer over a very large diff finds a few blockers and stops: a 297-file Omnia PR took
seven review rounds, each surfacing 1-3 different blockers. A small PR stays ONE shard ("all"); a
large one is split by area so each reviewer has a slice it can read file by file.

Reads one path per line, writes ``shard-dir/<shard>.txt`` (one path per line) for every non-empty
shard, prints the shard names as a JSON list on stdout (the workflow's matrix) and the shard sizes
on stderr. Stdlib only: CI runs it straight after checkout, before anything is installed.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from pathlib import Path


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


def main(argv: list[str]) -> int:
    """Partition the file list in ``argv[1]`` into ``argv[2]``; print the shard names."""
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    paths = Path(argv[1]).read_text(encoding="utf-8").splitlines()
    shards = ReviewShards.partition(paths)
    ReviewShards.write(shards, Path(argv[2]))
    for name, members in shards.items():
        print(f"{name}: {len(members)} files", file=sys.stderr)
    print(json.dumps(list(shards)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
