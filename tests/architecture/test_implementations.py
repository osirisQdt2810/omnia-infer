"""Implementation rule (I1): every implementation of an interface is its own subpackage.

A package that defines an interface (an abstract class: ``ABC``, ``ABCMeta`` or an
``@abstractmethod``, found by what it is, whatever its module is called) holds only that
contract, its registry and the modules its implementations share. A module beside the contract
that subclasses it is an implementation lying flat: it moves into a subpackage of its own, whose
``__init__.py`` exports the class and whose private modules sit inside (``core/kv_keys/pure/``,
``workers/stt/recognisers/parakeet/``). Where the depth and size limits (S2, S3) leave no room
for that, the implementations sit in a family package beside the contract, one module each and
no contract of their own (``server/bootstrap/commands/tools/``, ``inference/engines/text/``). A
subclass that other classes subclass in turn is shared by those implementations and may stay
beside the contract. A ``Protocol`` is structural (nothing subclasses it), so it is no contract
here. Omnia keeps the same rule (its R17).

The check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; it is run
once on the real tree and once on a synthetic tree with a planted violation, which it must
report.
"""

from __future__ import annotations

from tests.architecture.source_tree import SourceTree, last_name, synthetic_tree

TREE = SourceTree()


def flat_implementations(tree: SourceTree) -> list[str]:
    """I1: each class that subclasses an abstract class of a sibling module, and that no class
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
                                     f"{home.name}.{base} beside it; give it a subpackage")
    return sorted(found)


def test_no_implementation_lies_flat_beside_its_contract():
    assert flat_implementations(TREE) == []


_CONTRACT = ("from abc import ABC, abstractmethod\n"
             "class Base(ABC):\n"
             "    @abstractmethod\n"
             "    def run(self): ...\n")
_SUBCLASS = "from omnia_infer.x.contract import Base\nclass {0}(Base): ...\n"


def test_a_flat_implementation_is_reported_and_a_subpackage_is_not(tmp_path):
    tree = synthetic_tree(tmp_path, {
        "__init__.py": "", "x/__init__.py": "", "x/contract.py": _CONTRACT,
        "x/loose.py": _SUBCLASS.format("Loose"),
        "x/dotted.py": "from omnia_infer.x import contract\nclass Dotted(contract.Base): ...\n",
        "x/via.py": "from omnia_infer.x import Base\nclass Via(Base): ...\n",
        "x/good/__init__.py": "", "x/good/impl.py": _SUBCLASS.format("Good"),
        "x/shared.py": _SUBCLASS.format("Shared"),
        "x/good/deeper.py": "from omnia_infer.x.shared import Shared\n"
                            "class Deeper(Shared): ...\n",
    })
    assert [line.split(":")[0] for line in flat_implementations(tree)] == [
        "x/dotted.py", "x/loose.py", "x/via.py"]


def test_a_protocol_is_no_contract(tmp_path):
    tree = synthetic_tree(tmp_path, {
        "__init__.py": "", "x/__init__.py": "",
        "x/shape.py": "from typing import Protocol\n"
                      "class Shape(Protocol):\n    def area(self): ...\n",
        "x/square.py": "from omnia_infer.x.shape import Shape\nclass Square(Shape): ...\n",
    })
    assert flat_implementations(tree) == []
