"""Every path of this repository that CI, the native modules' ``ci.toml`` and the review's shards
name is there. A job is started by the files a change touches: a path that has moved starts
nothing, and nothing says so."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FILES = sorted([*(ROOT / ".github/workflows").glob("*.yml"), ROOT / "deploy/deps/manifest.toml",
                *(ROOT / "native").glob("*/*/ci.toml"), *(ROOT / "extensions").glob("*/ci.toml")])
#: Named so that they are never there: a secret the review must not read.
NEVER = frozenset({"deploy/*.env"})
#: A path that begins with one of the repository's folders; a pattern's ``\.`` is a dot.
_PATH = re.compile(r"(?<![\w./-])(?:\$REPO/|\$\{REPO\}/)?"
                   r"((?:src|tests|scripts|native|extensions|deploy)"
                   r"/[\w./*\\-]*(?:\([^()\s]*\)[\w./*\\-]*)?)")


def named(text: str) -> set[str]:
    """The paths ``text`` names; ``a/(b/|c\\.py)``, a pattern's choice, is one path each."""
    found = set()
    for match in _PATH.findall(text):
        head, bracket, rest = match.partition("(")
        choices = rest.partition(")")[0].split("|") if bracket else [""]
        found.update((head + choice).replace("\\.", ".").rstrip(".\\")
                     for choice in choices)
    return found


def missing(root: Path, text: str) -> list[str]:
    def there(path: str) -> bool:
        return any(root.glob(path.rstrip("/"))) if "*" in path else (root / path).exists()

    return sorted(path for path in named(text) - NEVER if not there(path))


@pytest.mark.parametrize("file", FILES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_path_it_names_is_there(file):
    assert missing(ROOT, file.read_text(encoding="utf-8")) == []


def test_a_path_that_has_moved_is_reported(tmp_path):
    (tmp_path / "src/new").mkdir(parents=True)
    (tmp_path / "src/new/a.py").write_text("")
    text = r"'^(src/new/(a\.py|b\.py)|src/old/)' src/new/** src/gone/** $REPO/src/new/c.txt"
    assert missing(tmp_path, text) == ["src/gone/**", "src/new/b.py", "src/new/c.txt",
                                       "src/old/"]
