"""No tracked file is a ``.patch`` or a ``.diff`` (D41, the 1.1 scope): kernels are real code
in ``extensions/`` and an engine is extended through its own extension points
(``extensions/omnia_ext/<engine>/``), never by patching its sources."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_no_tracked_file_is_a_patch():
    done = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=False)
    assert done.returncode == 0, f"git cannot list the tracked files: {done.stderr!r}"
    tracked = done.stdout.decode("utf-8").split("\0")
    on_disk = [path.relative_to(ROOT).as_posix() for folder in ("extensions",)
               for path in (ROOT / folder).rglob("*")]

    assert [path for path in (*tracked, *on_disk) if path.endswith((".patch", ".diff"))] == []
