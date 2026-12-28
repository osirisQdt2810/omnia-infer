"""Shape rules (H1-H4): the tree is the flow, and it is pinned by name.

    H1  the first two levels of ``omnia_infer/`` are the folders :data:`SHAPE` names, no more and no
        fewer: a new box, or a new part of one, is a decision, so it is made here first
    H2  an engine is a folder ``engines/<kind>/backends/<engine>/`` with an ``engine.py``; the
        folder's name is the engine's registered name, and the kind is one the client knows
    H3  nothing of an engine lies outside its folder: no module elsewhere is named after one, and
        no file that engines share spells an engine's name (:data:`SOFTWARE`: what two engines run)
    H4  an engine never imports another one: what two share, they extend

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must report.
"""

from __future__ import annotations

import re

import pytest

from omnia_infer.client.schemas.values import Kind
from tests.architecture.source_tree import SourceTree, synthetic_tree

TREE = SourceTree()
KINDS = frozenset(kind.value for kind in Kind)
#: Box -> its parts, in the order a request meets the boxes.
SHAPE: dict[str, frozenset[str]] = {
    "client": frozenset({"schemas", "streaming"}),
    "gateway": frozenset({"api", "link", "live", "pipeline", "quota", "workers"}),
    "router": frozenset({"filters", "memory", "pickers", "prompts", "scorers"}),
    "coordinator": frozenset({"admin", "agents", "gateways", "models", "placement", "quota",
                              "replicas"}),
    "agent": frozenset({"host", "kv", "local", "processes"}),
    "engines": KINDS | {"builds", "worker"},
    "library": frozenset({"catalog", "install"}),
    "core": frozenset({"contracts", "devices", "home", "kv_keys", "process", "telemetry"}),
    "bootstrap": frozenset({"commands", "shapes"}),
}
#: H3: what several engines run, and an engine is called after: its name where they share it.
SOFTWARE = {"engines/text/vllm_server/": "vllm", "engines/text/__init__.py": "vllm",
            "engines/worker/runtimes/": "mlx"}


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
    return {m.parts[3]: m.parts[1] for m in tree.modules
            if len(m.parts) == 5 and m.parts[0] == "engines" and m.name == "engine"}


def folders_without_an_engine(tree: SourceTree) -> list[str]:
    known = engine_folders(tree)
    return [f"{'/'.join(tree.package_parts(p))}/: no engine.py in it" for p in tree.packages
            if len(tree.package_parts(p)) == 4 and tree.package_parts(p)[0] == "engines"
            and p.parent.name == "backends" and p.name not in known]


# --- H3 ----------------------------------------------------------------------------------------
def engines_named_elsewhere(tree: SourceTree) -> list[str]:
    names = sorted(engine_folders(tree))
    bad = [f"{m.rel.as_posix()}: named after the engine {m.name}, outside its folder"
           for m in tree.modules if m.name in names]
    for module in tree.modules:
        rel = module.rel.as_posix()
        if module.parts[0] != "engines" or module.parts[2:3] == ("backends",):
            continue
        text = module.path.read_text(encoding="utf-8")
        for name in names:  # faster_whisper, also as faster-whisper; llamacpp, also as llama.cpp
            spelled = "[-_. ]?".join(re.escape(part) for part in name.split("_")).replace(
                "llamacpp", r"llama\.?cpp")
            if re.search(rf"(?<![a-z0-9]){spelled}(?![a-z0-9])", text, re.I) and not any(
                    rel.startswith(place) and name == run for place, run in SOFTWARE.items()):
                bad.append(f"{rel}: speaks of the engine {name}: what it says belongs there")
    return bad


# --- H4 ----------------------------------------------------------------------------------------
def engines_in_engines(tree: SourceTree) -> list[str]:
    bad = []
    for module in tree.modules:
        if len(module.parts) < 5 or module.parts[0] != "engines" or module.parts[2] != "backends":
            continue
        own = module.parts[3]
        for target in module.omnia_imports():
            parts = target.split(".")
            if len(parts) > 4 and parts[1] == "engines" and parts[3] == "backends" \
                    and parts[4] != own:
                bad.append(f"{module.rel.as_posix()}: {own} imports the engine {parts[4]}")
    return sorted(set(bad))


CHECKS = {"H1": unexpected_folders, "H2": folders_without_an_engine,
          "H3": engines_named_elsewhere, "H4": engines_in_engines}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_its_shape(rule):
    assert CHECKS[rule](TREE) == []


def test_an_engine_s_folder_carries_its_registered_name():
    from omnia_infer.engines.registry import ENGINES

    registered = {name: engine.kind.value for name, engine in ENGINES.items()}
    assert engine_folders(TREE) == registered
    assert {engine.__module__ for _name, engine in ENGINES.items()} == {
        f"omnia_infer.engines.{kind}.backends.{name}.engine" for name, kind in registered.items()}


# --- each check fails on a planted violation ---------------------------------------------------
_VIOLATIONS = {
    "H1": {"__init__.py": "", **{f"{box}/{part}/__init__.py": "" for box, parts in SHAPE.items()
                                 for part in parts}, **{f"{box}/__init__.py": "" for box in SHAPE},
           "gateway/cache/__init__.py": "", "services/__init__.py": ""},
    "H2": {"__init__.py": "", "engines/__init__.py": "", "engines/tts/__init__.py": "",
           "engines/tts/worker/__init__.py": "", "engines/tts/backends/__init__.py": "",
           "engines/tts/backends/say/__init__.py": "", "engines/tts/backends/piper/__init__.py": "",
           "engines/tts/backends/piper/engine.py": ""},
    "H3": {"__init__.py": "", "engines/__init__.py": "", "engines/tts/__init__.py": "",
           "engines/tts/backends/__init__.py": "", "engines/tts/backends/piper/__init__.py": "",
           "engines/tts/backends/piper/engine.py": "",
           "engines/tts/base.py": '"""As Piper does."""\n', "engines/tts/pipe.py": "PIPERS = 2\n",
           "gateway/__init__.py": "", "gateway/piper.py": ""},
    "H4": {"__init__.py": "", "engines/__init__.py": "", "engines/text/__init__.py": "",
           "engines/text/backends/__init__.py": "",
           "engines/text/backends/vllm/__init__.py": "",
           "engines/text/backends/vllm/engine.py": "",
           "engines/text/backends/mlx/__init__.py": "",
           "engines/text/backends/mlx/engine.py":
               "from omnia_infer.engines.text.backends.vllm.engine import VllmOptions\n"},
}
_EXPECTED_HITS = {"H1": 2, "H2": 1, "H3": 2, "H4": 1}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_shape_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)
