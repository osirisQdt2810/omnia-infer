"""The package layout rules (CONTRIBUTING.md, "Code layout"), checked on the source tree.

A package holds at most seven modules of its own: past that, it is split into subpackages named
after a responsibility, never a grab bag. Every package says what it is responsible for.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import omnia_infer

SOURCE = Path(omnia_infer.__file__).resolve().parent
#: The most modules a package may hold besides its ``__init__.py``.
MAX_MODULES = 7
#: Names that say nothing about what a package or module is responsible for.
GRAB_BAGS = frozenset({"utils", "util", "helpers", "helper", "misc", "common", "lib"})

PACKAGES = sorted(p.parent for p in SOURCE.rglob("__init__.py"))


def _relative(path: Path) -> str:
    return path.relative_to(SOURCE.parent).as_posix()


def test_the_tree_was_found():
    assert SOURCE.name == "omnia_infer" and len(PACKAGES) > 10


@pytest.mark.parametrize("package", PACKAGES, ids=_relative)
def test_a_package_holds_at_most_seven_modules_of_its_own(package):
    modules = sorted(p.name for p in package.glob("*.py") if p.name != "__init__.py")
    assert len(modules) <= MAX_MODULES, (
        f"{_relative(package)} holds {len(modules)} modules ({', '.join(modules)}): split it "
        "into subpackages by responsibility before adding another")


@pytest.mark.parametrize("package", PACKAGES, ids=_relative)
def test_a_package_says_what_it_is_responsible_for(package):
    tree = ast.parse((package / "__init__.py").read_text(encoding="utf-8"))
    assert ast.get_docstring(tree), f"{_relative(package)}/__init__.py has no docstring"


#: A specific, documented exception, not a loophole: ``workers/common/`` is named by the
#: architecture itself (§2.2) for ENGINE-SIDE code every worker shares — its own docstring says
#: exactly what belongs there (a stdlib HTTP front, shared args, one audio encoder, one asset
#: verifier), which is what this rule is really checking for.
_ALLOWED_GRAB_BAGS = frozenset({"omnia_infer/workers/common"})


def test_nothing_is_named_after_a_grab_bag():
    named = [_relative(p) for p in SOURCE.rglob("*") if p.stem in GRAB_BAGS]
    named = [p for p in named if p not in _ALLOWED_GRAB_BAGS]
    assert not named, f"name these after what they are responsible for: {named}"
