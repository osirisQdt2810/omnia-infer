"""Family rules (I1-I3): a package that holds variants of one thing has one shape, everywhere the
same.

    router/                    core/devices/              engines/tts/
      base.py    Scorer          base.py   DeviceProbe      base.py     TextToSpeechEngine
      scorers/                   probes/                    backends/
        prefix/scorer.py           nvidia/probe.py            kokoro/engine.py

    I1  a variant never lies beside the abstract class it implements: it has a folder of its own
    I2  an abstract class whose variants are in folders below it is in its package's ``base.py``
    I3  a variant's class is in the file named for its role, the last word of the class it
        implements (``Scorer`` -> ``scorer.py``, ``DeviceProbe`` -> ``probe.py``), and no folder
        holds two of them

A package of features or steps has no ``base.py`` and nothing here applies to it. A subclass that
other classes subclass in turn is shared by those variants and may stay beside the root. A
``Protocol`` is structural (nothing subclasses it), so it is no root here.

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must report.
"""

from __future__ import annotations

import re

import pytest

from tests.architecture.source_tree import SourceTree, is_abstract, last_name, synthetic_tree

TREE = SourceTree()


# --- I1 ----------------------------------------------------------------------------------------
def flat_implementations(tree: SourceTree) -> list[str]:
    """Each class that subclasses an abstract class of a sibling module, and that no class
    subclasses in turn."""
    shared = {last_name(base) for module in tree.modules for node in module.classes
              for base in node.bases}
    found = []
    for package in tree.packages:
        contracts = tree.contracts(package)
        modules, _ = tree.children(package)
        for module in modules:
            imported = {target for imp in module.imports for target in imp.targets}
            for node in module.classes:
                for base in map(last_name, node.bases):
                    home = contracts.get(base)
                    if home is None or home is module or node.name in shared:
                        continue
                    package_dotted = home.dotted.rpartition(".")[0]
                    if {home.dotted, f"{home.dotted}.{base}", f"{package_dotted}.{base}"} \
                            & imported:
                        found.append(f"{module.rel.as_posix()}: {node.name} implements "
                                     f"{home.name}.{base} beside it; give it a folder")
    return sorted(found)


# --- I2 ----------------------------------------------------------------------------------------
def roots_elsewhere(tree: SourceTree) -> list[str]:
    bad = []
    for module in tree.modules:
        if module.is_init or module.name == "base":
            continue
        for node in filter(is_abstract, module.classes):
            below = [m for m in tree.modules if module.path.parent in m.path.parent.parents
                     for c in m.classes if node.name in map(last_name, c.bases)]
            if below:
                bad.append(f"{module.rel.as_posix()}: {node.name} is the root of "
                           f"{below[0].rel.as_posix()}: its place is base.py")
    return bad


# --- I3 ----------------------------------------------------------------------------------------
def role(name: str) -> str:
    """The last word of a class's name: ``DeviceProbe`` is a probe."""
    return re.findall(r"[A-Z][a-z0-9]*", name)[-1].lower()


def misplaced_variants(tree: SourceTree) -> list[str]:
    roots = {node.name for module in tree.modules if module.name == "base"
             for node in module.classes}
    bad, held = [], {}
    for module in tree.modules:
        if module.is_init or module.name == "base":
            continue
        ours = {target.rpartition(".")[2] for target in module.omnia_imports()}
        played = {last_name(base) for node in module.classes for base in node.bases} & roots & ours
        if played and module.name not in {role(name) for name in played}:
            bad.append(f"{module.rel.as_posix()}: holds a {'/'.join(sorted(played))}: its file "
                       f"is {role(sorted(played)[0])}.py")
        for name in played:
            other = held.setdefault((module.path.parent, name), module)
            if other is not module:
                bad.append(f"{module.rel.as_posix()}: a second {name} beside "
                           f"{other.rel.name}: each has a folder of its own")
    return bad


CHECKS = {"I1": flat_implementations, "I2": roots_elsewhere, "I3": misplaced_variants}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_the_family_rule(rule):
    assert CHECKS[rule](TREE) == []


# --- each check fails on a planted violation ---------------------------------------------------
_CONTRACT = ("from abc import ABC, abstractmethod\n"
             "class Base(ABC):\n"
             "    @abstractmethod\n"
             "    def run(self): ...\n")
_SUBCLASS = "from omnia_infer.x.contract import Base\nclass {0}(Base): ...\n"
_SCORER = "import abc\nclass Scorer(abc.ABC): ...\n"
_LOAD = "from omnia_infer.x.base import Scorer\nclass Load(Scorer): ...\n"
_VIOLATIONS = {
    "I1": {"__init__.py": "", "x/__init__.py": "", "x/contract.py": _CONTRACT,
           "x/loose.py": _SUBCLASS.format("Loose"),
           "x/dotted.py": "from omnia_infer.x import contract\nclass Dotted(contract.Base): ...\n",
           "x/via.py": "from omnia_infer.x import Base\nclass Via(Base): ...\n",
           "x/good/__init__.py": "", "x/good/impl.py": _SUBCLASS.format("Good"),
           "x/shared.py": _SUBCLASS.format("Shared"),
           "x/good/deeper.py": "from omnia_infer.x.shared import Shared\n"
                               "class Deeper(Shared): ...\n"},
    "I2": {"__init__.py": "", "x/__init__.py": "", "x/scoring.py": _SCORER,
           "x/scorers/__init__.py": "", "x/scorers/load/__init__.py": "",
           "x/scorers/load/scorer.py": _LOAD},
    "I3": {"__init__.py": "", "x/__init__.py": "", "x/base.py": _SCORER,
           "x/scorers/__init__.py": "", "x/scorers/load/__init__.py": "",
           "x/scorers/load/scorer.py": _LOAD, "x/scorers/flat/__init__.py": "",
           "x/scorers/flat/one.py": _LOAD, "x/scorers/flat/scorer.py": _LOAD},
}
_EXPECTED_HITS = {"I1": 3, "I2": 1, "I3": 2}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_family_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)


def test_a_protocol_is_no_contract(tmp_path):
    tree = synthetic_tree(tmp_path, {
        "__init__.py": "", "x/__init__.py": "",
        "x/shape.py": "from typing import Protocol\n"
                      "class Shape(Protocol):\n    def area(self): ...\n",
        "x/square.py": "from omnia_infer.x.shape import Shape\nclass Square(Shape): ...\n",
    })
    assert flat_implementations(tree) == []


@pytest.mark.parametrize("name, word", [("Scorer", "scorer"), ("DeviceProbe", "probe"),
                                        ("KvKeys", "keys"), ("TextToSpeechEngine", "engine")])
def test_a_role_is_a_class_s_last_word(name, word):
    assert role(name) == word
