"""What a launch of one of our own workers says, read back for the tests."""

from __future__ import annotations

import json
from pathlib import Path


def told(launch) -> tuple[Path, dict]:
    """``(its weights' folder, its settings)``."""
    assert launch.argv[1:3] == ("-m", "omnia_infer.engines.worker")
    said = dict(zip(launch.argv[4::2], launch.argv[5::2], strict=True))
    return Path(said["--model-dir"]), json.loads(said.get("--settings", "{}"))
