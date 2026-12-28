"""What CI runs is what it was meant to run. A job that starts nothing, or leaves a test out, is
green all the same, and nothing says so:

- every path of this repository that CI, the native modules' ``ci.toml`` and the review's shards
  name is there: a job is started by the files a change touches;
- a test that waits for a variable a job sets lies where that job looks;
- no step pipes into a search that stops at its first match.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FILES = sorted([*(ROOT / ".github/workflows").glob("*.yml"), ROOT / "deploy/deps/manifest.toml",
                *(ROOT / "native").glob("*/*/ci.toml"), ROOT / "extensions/ci.toml"])
#: Named so that they are never there: a secret the review must not read.
NEVER = frozenset({"deploy/*.env"})
#: A path that begins with one of the repository's folders; a pattern's ``\.`` is a dot.
_PATH = re.compile(r"(?<![\w./-])(?:\$REPO/|\$\{REPO\}/)?"
                   r"((?:src|tests|scripts|native|extensions|deploy)"
                   r"/[\w./*\\-]*(?:\([^()\s]*\)[\w./*\\-]*)?)")
#: A value of a job's matrix.
_MATRIX = re.compile(r"\$\{\{ matrix\.(\w+) \}\}")
#: A variable a job gives its tests, in its ``env`` or exported in a step.
_GIVEN = re.compile(r"^\s+(?:export )?(OMNIA_INFER_\w+)[:=]", re.M)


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


def each_leg(job: str, line: str) -> str:
    """``line`` once for every value the matrix of ``job`` has for a name in it."""
    for name in set(_MATRIX.findall(line)):
        values = re.findall(rf"\b{name}: ([^\s,}}]+)", job)
        line = " ".join(line.replace(f"${{{{ matrix.{name} }}}}", value) for value in values)
    return line


def left_out(root: Path, workflow: str) -> list[str]:
    """The tests that read a variable one of the workflow's jobs sets, and that it does not run."""
    bad = []
    for job in re.split(r"^  (?=[\w-]+:$)", workflow, flags=re.M):
        run = [root / path for line in job.splitlines() if "pytest" in line
               for path in named(each_leg(job, line))]
        for variable in sorted(set(_GIVEN.findall(job))):
            waits = re.compile(rf"""environ(?:\.get\(|\[)["']{variable}["']""")
            bad += [f"{test.relative_to(root).as_posix()}: waits for {variable}, which a job sets "
                    "that does not run it" for test in sorted((root / "tests").rglob("*.py"))
                    if waits.search(test.read_text(encoding="utf-8"))
                    and not any(test.is_relative_to(place) for place in run)]
    return bad


def stopping_early(workflow: str) -> list[str]:
    """``... | grep -q``: it closes the pipe at the first match, what still writes a long list is
    killed, and GitHub's ``pipefail`` turns the match into none (``grep -q ... <<< "$list"``)."""
    return [line.strip() for line in workflow.splitlines()
            if re.search(r"(?<!\|)\|\s*grep\s+-\w*q", line)]


@pytest.mark.parametrize("file", FILES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_path_it_names_is_there(file):
    assert missing(ROOT, file.read_text(encoding="utf-8")) == []


def test_a_path_that_has_moved_is_reported(tmp_path):
    (tmp_path / "src/new").mkdir(parents=True)
    (tmp_path / "src/new/a.py").write_text("")
    text = r"'^(src/new/(a\.py|b\.py)|src/old/)' src/new/** src/gone/** $REPO/src/new/c.txt"
    assert missing(tmp_path, text) == ["src/gone/**", "src/new/b.py", "src/new/c.txt",
                                       "src/old/"]


WORKFLOWS = [file for file in FILES if file.suffix == ".yml"]


@pytest.mark.parametrize("file", WORKFLOWS, ids=lambda p: p.name)
def test_a_job_runs_every_test_it_was_made_for_however_long_the_change(file):
    text = file.read_text(encoding="utf-8")
    assert left_out(ROOT, text) == [] and stopping_early(text) == []


def test_a_test_left_out_and_a_search_that_stops_early_are_reported(tmp_path):
    for name in ("worker/test_a.py", "backends/x/test_b.py"):
        (tmp_path / "tests" / name).parent.mkdir(parents=True)
        (tmp_path / "tests" / name).write_text('os.environ.get("OMNIA_INFER_X_DIR", "")\n')
    text = """jobs:
  x:
    steps:
      - env:
          OMNIA_INFER_X_DIR: here
        run: |
          printf '%s\\n' "$changed" | grep -Eq '^src/'
          [ -z "$changed" ] || grep -Eq '^src/' <<< "$changed"
          python -m pytest -q tests/worker
  y:
    steps: []
"""
    assert [bad.split(":")[0] for bad in left_out(tmp_path, text)] == ["tests/backends/x/test_b.py"]
    assert len(stopping_early(text)) == 1
    in_two_legs = text.replace("    steps:\n      - env:", """    strategy:
      matrix:
        include:
          - { engine: x, os: ubuntu }
          - { engine: other, os: macos }
    steps:
      - env:""").replace("tests/worker", "tests/worker tests/backends/${{ matrix.engine }}")
    assert left_out(tmp_path, in_two_legs) == []
    assert left_out(tmp_path, in_two_legs.replace("engine: x", "engine: y")) != []
