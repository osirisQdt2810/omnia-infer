"""Merging rules (M1, M3, M4): a small module only one sibling uses is part of that sibling, and a
module holding several public classes says so in its docstring.

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must
report.
"""

from __future__ import annotations

import ast
import fnmatch

import pytest

from tests.architecture.source_tree import SourceTree, synthetic_tree

TREE = SourceTree()
#: M1: a module under this many lines is a merge candidate.
SMALL = 40
#: M3: exempt from M1 whatever their length, by path under ``omnia_infer/`` — one-per-module
#: extensions and catalog data (``__init__.py``/``__main__.py`` are never candidates).
EXEMPT = {
    "library/catalog/entries/*.py": "catalog entry data, one module per kind",
    "engines/*/*/*.py": "a part of one engine, at its fixed place",
    "engines/*/base.py": "what a kind of engine offers, one module each",
    "core/devices/probes/*.py": "a device probe, one module each",
    "bootstrap/commands/*/*.py": "a command, one module each",
    "gateway/api/openai/*.py": "a router, one module each",
    "coordinator/admin/api/*.py": "a router, one module each",
    "coordinator/admin/jobs/*/step.py": "a job step, one module each",
    "router/*/*.py": "a router filter, scorer or picker, one module each",
    "engines/*/*/worker/pins.py": "a worker's pin table, generated from the manifest (D39)",
}


def _exempt(path: str) -> bool:
    return any(fnmatch.fnmatch(path, pattern) for pattern in EXEMPT)


# --- M1 ----------------------------------------------------------------------------------------
def small_modules_with_one_user(tree: SourceTree) -> list[str]:
    bad = []
    for module in tree.modules:
        if module.is_init or module.is_main or module.lines >= SMALL \
                or _exempt(module.rel.as_posix()):
            continue
        own_init = module.path.parent / "__init__.py"
        users = [m for m in tree.importers_of(module) if m.path != own_init]
        if len(users) == 1 and users[0].path.parent == module.path.parent:
            bad.append(f"{module.rel} ({module.lines} lines) is imported only by "
                       f"{users[0].rel.name}: merge it there")
    return bad


# --- M4 ----------------------------------------------------------------------------------------
def unlisted_public_classes(tree: SourceTree) -> list[str]:
    """A module holding several public classes names each in its docstring (M4's checkable
    half; "one primary class per real class" stays a review judgement)."""
    bad = []
    for module in tree.modules:
        if module.is_init:
            continue
        classes = [node for node in module.tree.body if isinstance(node, ast.ClassDef)
                   and not node.name.startswith("_")]
        if len(classes) < 2:
            continue
        missing = [c.name for c in classes if c.name not in module.docstring]
        if missing:
            bad.append(f"{module.rel}: holds {len(classes)} public classes; its docstring does "
                       f"not name {', '.join(missing)}")
    return bad


CHECKS = {"M1": small_modules_with_one_user, "M4": unlisted_public_classes}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_the_merging_rule(rule):
    assert CHECKS[rule](TREE) == []


def test_every_exemption_still_matches_a_module():
    """An exemption that matches nothing is a stale loophole."""
    paths = [m.rel.as_posix() for m in TREE.modules]
    stale = [p for p in EXEMPT if not any(fnmatch.fnmatch(path, p) for path in paths)]
    assert stale == []


# --- each check fails on a planted violation ---------------------------------------------------
_VIOLATIONS = {
    "M1": {"__init__.py": "", "x/__init__.py": "from omnia_infer.x.tiny import Tiny\n",
           "x/tiny.py": "class Tiny:\n    pass\n",
           "x/big.py": "from omnia_infer.x.tiny import Tiny\n" + "\n" * 50,
           "x/shared.py": "class Shared:\n    pass\n",
           "x/one.py": "from omnia_infer.x import shared\n",
           "y/__init__.py": "", "y/two.py": "import omnia_infer.x.shared\n"},
    "M4": {"__init__.py": "", "x/__init__.py": "",
           "x/two.py": '"""Holds A."""\n\nclass A:\n    pass\n\n\nclass B:\n    pass\n'},
}
_EXPECTED_HITS = {"M1": 1, "M4": 1}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_merging_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)
