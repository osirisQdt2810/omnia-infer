"""Shape rules (H1-H3): the tree is the flow, and it is pinned by name.

    H1  the first two levels of ``omnia_infer/`` are the folders :data:`SHAPE` names, no more and no
        fewer: a new box, or a new part of one, is a decision, so it is made here first
    H2  an engine is a folder ``engines/<kind>/<engine>/`` with an ``engine.py``; the folder's name
        is the engine's registered name, and the kind is one the client knows
    H3  nothing of an engine lies outside its folder: no module elsewhere is named after one

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must report.
"""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Kind
from tests.architecture.source_tree import SourceTree, synthetic_tree

TREE = SourceTree()
KINDS = frozenset(kind.value for kind in Kind)
#: Box -> its parts, in the order a request meets the boxes.
SHAPE: dict[str, frozenset[str]] = {
    "client": frozenset({"schemas", "streaming"}),
    "gateway": frozenset({"api", "link", "live", "pipeline", "quota", "workers"}),
    "router": frozenset({"filters", "pickers", "prompts", "scorers"}),
    "coordinator": frozenset({"admin", "agents", "gateways", "models", "placement", "quota",
                              "replicas"}),
    "agent": frozenset({"host", "kv", "local"}),
    "engines": KINDS | {"worker"},
    "library": frozenset({"catalog", "install"}),
    "core": frozenset({"contracts", "devices", "home", "kv_keys", "process", "telemetry"}),
    "bootstrap": frozenset({"commands", "shapes"}),
}
#: Folders of ``engines/`` that hold no kind.
NOT_A_KIND = frozenset({"worker"})
#: H3: modules that carry an engine's name outside its folder, and why.
NAMED_ELSEWHERE: dict[str, str] = {}


# --- H1 ----------------------------------------------------------------------------------------
def unexpected_folders(tree: SourceTree) -> list[str]:
    bad = []
    for box, parts in {"": frozenset(SHAPE), **SHAPE}.items():
        _, found = tree.children(tree.root / box if box else tree.root)
        names = {p.name for p in found}
        bad += [f"{box or 'omnia_infer'}/: a folder {name}/ that the shape does not name"
                for name in sorted(names - parts)]
        bad += [f"{box or 'omnia_infer'}/: its folder {name}/ is gone"
                for name in sorted(parts - names)]
    return bad


# --- H2 ----------------------------------------------------------------------------------------
def engine_folders(tree: SourceTree) -> dict[str, str]:
    """engine folder's name -> its kind."""
    return {m.parts[2]: m.parts[1] for m in tree.modules
            if len(m.parts) == 4 and m.parts[0] == "engines" and m.name == "engine"}


def folders_without_an_engine(tree: SourceTree) -> list[str]:
    known = engine_folders(tree)
    return [f"{'/'.join(tree.package_parts(p))}/: no engine.py in it" for p in tree.packages
            if len(tree.package_parts(p)) == 3 and tree.package_parts(p)[0] == "engines"
            and tree.package_parts(p)[1] not in NOT_A_KIND
            and p.name != "worker" and p.name not in known]


# --- H3 ----------------------------------------------------------------------------------------
def engines_named_elsewhere(tree: SourceTree) -> list[str]:
    names = set(engine_folders(tree))
    return [f"{m.rel.as_posix()}: named after the engine {m.name}, outside its folder"
            for m in tree.modules
            if m.name in names and m.rel.as_posix() not in NAMED_ELSEWHERE]


CHECKS = {"H1": unexpected_folders, "H2": folders_without_an_engine,
          "H3": engines_named_elsewhere}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_its_shape(rule):
    assert CHECKS[rule](TREE) == []


def test_an_engine_s_folder_carries_its_registered_name():
    from omnia_infer.engines.registry import ENGINES

    registered = {name: engine.kind.value for name, engine in ENGINES.items()}
    assert engine_folders(TREE) == registered
    assert {engine.__module__ for _name, engine in ENGINES.items()} == {
        f"omnia_infer.engines.{kind}.{name}.engine" for name, kind in registered.items()}


# --- each check fails on a planted violation ---------------------------------------------------
_VIOLATIONS = {
    "H1": {"__init__.py": "", **{f"{box}/{part}/__init__.py": "" for box, parts in SHAPE.items()
                                 for part in parts}, **{f"{box}/__init__.py": "" for box in SHAPE},
           "gateway/cache/__init__.py": "", "services/__init__.py": ""},
    "H2": {"__init__.py": "", "engines/__init__.py": "", "engines/tts/__init__.py": "",
           "engines/tts/worker/__init__.py": "", "engines/tts/say/__init__.py": "",
           "engines/tts/backends/piper/__init__.py": "", "engines/tts/backends/piper/engine.py": ""},
    "H3": {"__init__.py": "", "engines/__init__.py": "", "engines/tts/__init__.py": "",
           "engines/tts/backends/piper/__init__.py": "", "engines/tts/backends/piper/engine.py": "",
           "gateway/__init__.py": "", "gateway/piper.py": ""},
}
_EXPECTED_HITS = {"H1": 2, "H2": 1, "H3": 1}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_shape_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)
