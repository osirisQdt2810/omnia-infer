"""A module stays short enough to have one responsibility (CONTRIBUTING.md, "Code layout").

Past :data:`MAX_MODULE_LINES` a module is split by responsibility. A module already longer when
this rule is added would be listed in :data:`LONG_MODULES` with a ceiling — a shrink-only
ratchet: listed may not grow past its ceiling, and its entry goes once the module is back within
the limit (or gone). Nothing is listed yet: every module in this tree is already short.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import omnia_infer

SOURCE = Path(omnia_infer.__file__).resolve().parent
MAX_MODULE_LINES = 600

#: ``{path under src/omnia_infer: ceiling}`` of the modules over the limit. Only ever shrinks.
LONG_MODULES: dict[str, int] = {}


def _relative(path: Path) -> str:
    return path.relative_to(SOURCE).as_posix()


@pytest.fixture(scope="module")
def lengths() -> dict[str, int]:
    return {_relative(path): len(path.read_text(encoding="utf-8").splitlines())
           for path in SOURCE.rglob("*.py") if "__pycache__" not in path.parts}


def test_no_module_outgrows_its_ceiling(lengths):
    over = {path: count for path, count in lengths.items()
           if count > LONG_MODULES.get(path, MAX_MODULE_LINES)}

    assert over == {}, f"split these by responsibility: {over}"


def test_the_ratchet_drops_every_module_back_within_the_limit(lengths):
    stale = {path: lengths.get(path) for path in LONG_MODULES
            if lengths.get(path, 0) <= MAX_MODULE_LINES}

    assert stale == {}, (f"drop these LONG_MODULES entries: they hold {MAX_MODULE_LINES} lines "
                        f"or fewer now (None: the module is gone): {stale}")
