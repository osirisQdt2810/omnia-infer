"""What a launch says, read back for the tests."""

from __future__ import annotations

import json
from pathlib import Path


def flag(argv, name: str) -> str:
    """What follows ``name`` on a command line."""
    argv = list(argv)
    return argv[argv.index(name) + 1]


def told(launch) -> tuple[Path, dict]:
    """``(its weights' folder, its settings)``, of one of our own workers."""
    assert launch.argv[1:3] == ("-m", "omnia_infer.engines.worker")
    said = dict(zip(launch.argv[4::2], launch.argv[5::2], strict=True))
    return Path(said["--model-dir"]), json.loads(said.get("--settings", "{}"))
