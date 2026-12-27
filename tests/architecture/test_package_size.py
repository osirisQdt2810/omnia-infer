"""Size rules (S1-S3, S5-S8; S4, the line limit, is ``test_module_length.py``): small packages,
a shallow tree, no lone module without a reason, every ``__init__.py`` saying what its package
holds, and no other module declaring an ``__all__`` (its package's says what is public).

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must
report.
"""

from __future__ import annotations

import ast

import pytest

from tests.architecture.source_tree import SourceTree, last_name, synthetic_tree

TREE = SourceTree()
#: S1: the most modules a package may hold; ``__init__.py`` is not counted, ``__main__.py`` is.
MAX_MODULES = 7
#: S1: folders that are one list of like things, one module each, and may grow.
WIDE = {("gateway", "api", "openai"): "one route file per kind of request",
        ("coordinator", "admin", "api"): "one route file per part of the admin API",
        ("library", "catalog", "entries"): "one file of entries per kind of model",
        ("bootstrap", "commands", "tools", "bench"): "the load test, and the command that runs it"}
#: S2: the most subpackages a package may hold, below the first two levels, which are pinned by name
#: (``test_shape.py``), and below a kind of engine, which holds one folder per engine.
MAX_SUBPACKAGES = 6
#: S3: the most package levels below ``omnia_infer/``; an engine's folder is itself on the third, so
#: there are more under ``engines/``.
MAX_DEPTH, MAX_DEPTH_ENGINES = 4, 6
#: S5: leaf packages that may hold one module, as one member of a family mirroring a fixed axis
#: (an implementation of its parent's contract is one too, found by ``_implements_parent``).
LONE_MODULE_PACKAGES = frozenset({("agent", "local"),  # one of the agent's shapes, host/ the other
                                  ("gateway", "api", "sound_alikes")})  # beside its data/


def _rel(tree: SourceTree, package) -> str:
    return package.relative_to(tree.root).as_posix() or "."


# --- S1, S2 ------------------------------------------------------------------------------------
def crowded_packages(tree: SourceTree) -> list[str]:
    bad = []
    for package in tree.packages:
        modules, subpackages = tree.children(package)
        parts = tree.package_parts(package)
        if len(modules) > MAX_MODULES and parts not in WIDE:
            bad.append(f"{_rel(tree, package)}: {len(modules)} modules (at most {MAX_MODULES})")
        if len(subpackages) > MAX_SUBPACKAGES and len(parts) > 1 \
                and parts != ("engines", parts[-1]):
            bad.append(f"{_rel(tree, package)}: {len(subpackages)} subpackages "
                       f"(at most {MAX_SUBPACKAGES})")
    return bad


# --- S3 ----------------------------------------------------------------------------------------
def deep_packages(tree: SourceTree) -> list[str]:
    def limit(parts) -> int:
        return MAX_DEPTH_ENGINES if parts[0] == "engines" else MAX_DEPTH

    return [f"{_rel(tree, p)}: {len(parts)} levels deep (at most {limit(parts)})"
            for p in tree.packages if (parts := tree.package_parts(p))
            and len(parts) > limit(parts)]


# --- S5 ----------------------------------------------------------------------------------------
def lone_modules(tree: SourceTree) -> list[str]:
    bad = []
    for package in tree.packages:
        modules, subpackages = tree.children(package)
        if not subpackages and len(modules) == 1 \
                and tree.package_parts(package) not in LONE_MODULE_PACKAGES \
                and not _implements_parent(tree, package, modules[0]) \
                and modules[0].name != "engine" and package.name != "worker":
            bad.append(f"{_rel(tree, package)}: a leaf package with one module; merge it into "
                       "its parent, or list it as one of a family mirroring a fixed axis")
    return bad


def _implements_parent(tree: SourceTree, package, module) -> bool:
    """``module`` subclasses an abstract class of its package's parent: the package is one
    implementation of that contract (I1, ``test_implementations.py``)."""
    contracts = tree.contracts(package.parent)
    return any(last_name(base) in contracts for node in module.classes for base in node.bases)


# --- S6, S7 ------------------------------------------------------------------------------------
def init_files(tree: SourceTree) -> list[str]:
    bad = []
    for package in tree.packages:
        init = next(m for m in tree.modules if m.path == package / "__init__.py")
        modules, subpackages = tree.children(package)
        where = f"{_rel(tree, package)}/__init__.py"
        if not init.docstring:
            bad.append(f"{where}: no docstring")
            continue
        unlisted = [f"{m.name}.py" for m in modules if f"{m.name}.py" not in init.docstring]
        unlisted += [f"{p.name}/" for p in subpackages if f"{p.name}/" not in init.docstring]
        if unlisted:
            bad.append(f"{where}: its docstring does not list {', '.join(unlisted)}")
        if init.imports and not _declares_all(init.tree):
            bad.append(f"{where}: no __all__ re-exporting the package's public names")
    return bad


def _declares_all(tree: ast.Module) -> bool:
    return any(isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
               for node in tree.body)


# --- S8 ----------------------------------------------------------------------------------------
def module_all(tree: SourceTree) -> list[str]:
    return [f"{m.rel.as_posix()}: declares __all__; its package's __init__.py says what is "
            "public" for m in tree.modules if m.name != "__init__" and _declares_all(m.tree)]


# --- the checks on the real tree ---------------------------------------------------------------
CHECKS = {"S1/S2": crowded_packages, "S3": deep_packages, "S5": lone_modules,
          "S6/S7": init_files, "S8": module_all}


def test_the_tree_was_found():
    assert TREE.root.name == "omnia_infer" and len(TREE.packages) > 30


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_the_size_rule(rule):
    assert CHECKS[rule](TREE) == []


# --- each check fails on a planted violation ---------------------------------------------------
def _crowded() -> dict[str, str]:
    files = {"__init__.py": '"""root"""\n', "x/__init__.py": '"""x"""\n'}
    files.update({f"x/m{i}.py": "" for i in range(8)})
    files.update({f"w/w/y{i}/__init__.py": '"""y"""\n' for i in range(7)})
    files.update({"w/__init__.py": "", "w/w/__init__.py": ""})
    return files


_VIOLATIONS = {
    "S1/S2": _crowded(),
    "S3": {"__init__.py": "", **{"/".join("abcde"[:n]) + "/__init__.py": "" for n in
                                 range(1, 6)}},
    "S5": {"__init__.py": "", "x/__init__.py": "", "x/only.py": "",
           "y/__init__.py": "", "y/contract.py": "import abc\nclass Base(abc.ABC): ...\n",
           "y/impl/__init__.py": "", "y/impl/one.py": "class One(Base): ...\n",
           "y/plain/__init__.py": "", "y/plain/one.py": "class Plain: ...\n"},
    "S6/S7": {"__init__.py": '"""root: x/ inference/ server/"""\nimport os\n',
              "x/__init__.py": '"""x: lists nothing"""\n', "x/a.py": "",
              "inference/__init__.py": '"""inference: m.py"""\n', "inference/m.py": "",
              "server/__init__.py": ""},
    "S8": {"__init__.py": '"""root"""\n__all__ = []\n', "a.py": '__all__ = ["A"]\n',
           "b.py": "A = 1\n"},
}
_EXPECTED_HITS = {"S1/S2": 2, "S3": 1, "S5": 2, "S6/S7": 3, "S8": 1}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_size_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)
