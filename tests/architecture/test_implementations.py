"""Family rules (I1-I4): a package that holds variants of one thing has one shape, everywhere the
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
    I4  a root spells no variant's name: an ``if engine == "piper"`` belongs in piper's folder, as
        a method the root declares

A package of features or steps has no ``base.py`` and nothing here applies to it. A subclass that
other classes subclass in turn is shared by those variants and may stay beside the root. A
``Protocol`` is structural (nothing subclasses it), so it is no root here.

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must report.
"""

from __future__ import annotations

import ast
import re

import pytest

from tests.architecture.source_tree import SourceTree, is_abstract, last_name, synthetic_tree

TREE = SourceTree()
#: I4: what is still to go: a knob's values, listed beside the abstract class.
SPELLED = {("engines/stt/worker/streaming/base.py", "redecode")}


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


# --- I4 ----------------------------------------------------------------------------------------
def variants(tree: SourceTree, root) -> set[str]:
    """The names of the variants of what ``root`` declares, however deep: an engine's name for what
    lies in an engine's folder, the folder's own elsewhere."""
    declared, names = {node.name for node in root.classes}, set()
    for _level in range(4):  # a root, a kind's own root, a variant built on another
        for module in (m for m in tree.modules if m is not root):
            for node in module.classes:
                if declared & set(map(last_name, node.bases)):
                    declared.add(node.name)
                    if module.name != "base":
                        folders = module.package_parts
                        names.add(folders[folders.index("backends") + 1] if "backends" in folders
                                  else folders[-1])
    return names


def named_variants(tree: SourceTree) -> list[tuple[str, str]]:
    """``(root, name)`` of each variant a root's code spells; a docstring may explain one."""
    found = []
    for root in (m for m in tree.modules if m.name == "base"):
        notes = {id(node.value) for node in ast.walk(root.tree) if isinstance(node, ast.Expr)}
        spelled = {node.value for node in ast.walk(root.tree) if isinstance(node, ast.Constant)
                   and isinstance(node.value, str) and id(node) not in notes}
        found += [(root.rel.as_posix(), name) for name in sorted(spelled & variants(tree, root))]
    return found


def roots_that_name_a_variant(tree: SourceTree) -> list[str]:
    return [f"{root}: names its variant {name!r}: declare a method, and let {name} answer"
            for root, name in named_variants(tree) if (root, name) not in SPELLED]


CHECKS = {"I1": flat_implementations, "I2": roots_elsewhere, "I3": misplaced_variants,
          "I4": roots_that_name_a_variant}


def test_a_name_still_spelled_leaves_the_list_once_it_is_gone():
    assert sorted(SPELLED - set(named_variants(TREE))) == []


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
    "I4": {"engines/base.py": "import abc\nclass Engine(abc.ABC):\n    def f(self, name):\n"
                              "        return 1 if name == 'piper' else 0\n",
           "engines/tts/base.py": "from omnia_infer.engines.base import Engine\n"
                                  "class Speech(Engine):\n    \"\"\"Not only kokoro.\"\"\"\n"
                                  "    FAST = ('kokoro', 'other')\n",
           "engines/tts/backends/piper/engine.py":
               "from omnia_infer.engines.tts.base import Speech\nclass Piper(Speech):\n"
               "    name = 'piper'\n",
           "engines/tts/backends/kokoro/engine.py":
               "from omnia_infer.engines.tts.base import Speech\nclass Kokoro(Speech): ...\n"},
}
_EXPECTED_HITS = {"I1": 3, "I2": 1, "I3": 2, "I4": 2}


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
