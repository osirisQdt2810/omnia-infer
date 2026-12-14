"""``GitChanges``: the files a pull request changes, as the Test plan's ``deps impact`` reads them
(``git diff --name-only <base>``: the checkout against the base commit)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional


class GitChanges:
    def __init__(self, root: Path) -> None:
        self._root = root

    def since(self, ref: str) -> Optional[tuple[str, ...]]:
        """The repository paths changed since ``ref``; None when git cannot say (no such ref, a
        shallow clone, no git): the caller then treats every module as affected."""
        try:
            done = subprocess.run(["git", "diff", "--name-only", ref], cwd=self._root,
                                  capture_output=True, text=True, check=False)
        except OSError:
            return None
        if done.returncode != 0:
            return None
        return tuple(line for line in done.stdout.splitlines() if line.strip())
