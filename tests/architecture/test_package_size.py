"""Size rules (S1, S3, S5-S8; S4, the line limit, is ``test_module_length.py``): small packages,
a shallow tree, no lone module without a reason, every ``__init__.py`` saying what its package
holds, and no other module declaring an ``__all__`` (its package's says what is public).

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must
report.
"""

from __future__ import annotations

import ast
import re

import pytest

from tests.architecture.source_tree import SourceTree, last_name, synthetic_tree

TREE = SourceTree()
#: S1: the most modules a package may hold; ``__init__.py`` is not counted, ``__main__.py`` is.
#: Folders have no limit: a family of thirty engines is still easy to read.
MAX_MODULES = 5
#: S1: what is over it, and why. ``client/`` is copied by other programs, which import these modules
#: by name: it is frozen (CONTRIBUTING.md, "Compatibility promise").
WHOLE = {("client",): 6, ("client", "schemas", "admin"): 6, ("client", "schemas", "openai"): 7,
         ("engines", "stt", "worker"): 6}  # its HTTP side and its live side, still apart
#: S3: the most package levels below ``omnia_infer/``.
MAX_DEPTH = 7
#: S5: leaf packages that may hold one module, as one member of a family mirroring a fixed axis
#: (an implementation of its parent's contract is one too, found by ``_implements_parent``).
LONE_MODULE_PACKAGES = frozenset({
    ("agent", "local"),  # one of the agent's shapes, host/ the other
    ("agent", "processes"),  # one engine process and everything it owns
    ("gateway", "api", "openai", "audio", "sound_alikes")})  # beside its data/
#: S6: folders whose members are found by their folder (``Registry.fill``). Their note says what a
#: member is and lists none, so that a new one is no edit.
FOUND_BY_FOLDER = frozenset({"backends", "filters", "pickers", "probes", "scorers"})


def _rel(tree: SourceTree, package) -> str:
    return package.relative_to(tree.root).as_posix() or "."


# --- S1 ----------------------------------------------------------------------------------------
def crowded_packages(tree: SourceTree) -> list[str]:
    bad = []
    for package in tree.packages:
        modules, _ = tree.children(package)
        parts = tree.package_parts(package)
        if len(modules) > WHOLE.get(parts, MAX_MODULES):
            bad.append(f"{_rel(tree, package)}: {len(modules)} modules (at most "
                       f"{WHOLE.get(parts, MAX_MODULES)}): find the line inside it")
    return bad


# --- S3 ----------------------------------------------------------------------------------------
def deep_packages(tree: SourceTree) -> list[str]:
    return [f"{_rel(tree, p)}: {len(parts)} levels deep (at most {MAX_DEPTH})"
            for p in tree.packages if len(parts := tree.package_parts(p)) > MAX_DEPTH]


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
    """``module`` subclasses an abstract class of a package above its own or, inside an engine, of
    its kind's ``worker/``: its folder is one variant of that family (I1,
    ``test_implementations.py``)."""
    folders, parts = [*package.parents], tree.package_parts(package)
    if parts[2:3] == ("backends",):
        folders.append(tree.root.joinpath(*parts[:2], "worker"))
    above = {name for folder in folders if folder.is_relative_to(tree.root)
             for name in tree.contracts(folder)}
    return any(last_name(base) in above for node in module.classes for base in node.bases)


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
        listed = re.findall(r"^\s*([\w.]+\.py|\w+/)\s{2,}\S", init.docstring, re.M)
        gone = [name for name in listed if not (package / name).exists()]
        if gone:
            bad.append(f"{where}: its docstring lists {', '.join(gone)}, which is not there")
        held = [f"{m.name}.py" for m in modules] + [f"{p.name}/" for p in subpackages]
        unlisted = [name for name in held if name not in init.docstring]
        if unlisted and package.name not in FOUND_BY_FOLDER:
            bad.append(f"{where}: its docstring does not list {', '.join(unlisted)}")
        own = ".".join((tree.root.name, *tree.package_parts(package)))
        bad += [f"{where}: takes from {imp.targets[0]}, which is not in it" for imp in init.imports
                if imp.top == tree.root.name and not f"{imp.targets[0]}.".startswith(f"{own}.")]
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
CHECKS = {"S1": crowded_packages, "S3": deep_packages, "S5": lone_modules,
          "S6/S7": init_files, "S8": module_all}


def test_the_tree_was_found():
    assert TREE.root.name == "omnia_infer" and len(TREE.packages) > 30


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_the_size_rule(rule):
    assert CHECKS[rule](TREE) == []


# --- each check fails on a planted violation ---------------------------------------------------
def _crowded() -> dict[str, str]:
    files = {"__init__.py": '"""root"""\n', "x/__init__.py": '"""x"""\n'}
    files.update({f"x/m{i}.py": "" for i in range(6)})
    return files


_VIOLATIONS = {
    "S1": _crowded(),
    "S3": {"__init__.py": "", **{"/".join("abcdefgh"[:n]) + "/__init__.py": "" for n in
                                 range(1, 9)}},
    "S5": {"__init__.py": "", "x/__init__.py": "", "x/only.py": "",
           "y/__init__.py": "", "y/contract.py": "import abc\nclass Base(abc.ABC): ...\n",
           "y/impl/__init__.py": "", "y/impl/one.py": "class One(Base): ...\n",
           "y/plain/__init__.py": "", "y/plain/one.py": "class Plain: ...\n"},
    "S6/S7": {"__init__.py": '"""x/ inference/ server/ stale/ far/"""\nimport os\n',
              "x/__init__.py": '"""x: lists nothing"""\n', "x/a.py": "",
              "inference/__init__.py": '"""inference: m.py"""\n', "inference/m.py": "",
              "server/__init__.py": "",
              "backends/__init__.py": '"""One folder each."""\n',
              "backends/a/__init__.py": '"""a"""\n',
              "far/__init__.py": '"""Far."""\nfrom omnia_infer.x.a import A\n__all__ = ["A"]\n',
              "stale/__init__.py": '"""stale\n\n    gone.py  It left.\n"""\n'},
    "S8": {"__init__.py": '"""root"""\n__all__ = []\n', "a.py": '__all__ = ["A"]\n',
           "b.py": "A = 1\n"},
}
_EXPECTED_HITS = {"S1": 1, "S3": 1, "S5": 2, "S6/S7": 6, "S8": 1}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_size_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)
