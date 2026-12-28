"""Layer rules (L1-L4): which box of the flow may import which.

    bootstrap  >  gateway | coordinator | agent  >  router | library  >  engines  >  core  >  client

    L1  an import goes down this line only, wherever the statement sits (module level, under
        ``TYPE_CHECKING``, in a function). Boxes between two ``>`` never import each other: what
        they say to one another is in ``core/contracts/``
    L2  a third-party library is imported in its own few places, and nowhere else (an engine's
        worker side aside: it imports what its own environment holds, ``test_workers.py``)
    L3  what serves a model reads what is installed and can never install (D7)
    L4  an import names its target whole: where a relative one goes, no rule here can see

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must report.
"""

from __future__ import annotations

import fnmatch
from pathlib import Path

import pytest

from tests.architecture.source_tree import SourceTree, root_name, stdlib, synthetic_tree, unit_of

TREE = SourceTree()
_LOW = {"client", "core"}
#: L1: box -> the boxes it may import, besides itself.
MAY: dict[str, set[str]] = {
    "client": set(),
    "core": {"client"},
    "engines": _LOW,
    "library": _LOW | {"engines"},
    "router": _LOW,
    "gateway": _LOW | {"library", "router"},
    "coordinator": _LOW | {"engines", "library", "router"},
    "agent": _LOW | {"library"},
    "bootstrap": _LOW | {"agent", "coordinator", "engines", "gateway", "library", "router"},
    "cli": _LOW | {"bootstrap"},
    "__main__": {"cli"},
}
#: Outside the line: the package root and the environment knobs (``envs.py``, stdlib only).
EVERYWHERE = frozenset({"__init__", "envs"})
#: L1: imports that go the wrong way: none, and none is ever added.
KNOWN: frozenset[tuple[str, str]] = frozenset()
#: L2: library -> where it may be imported, by dotted path under ``omnia_infer``.
THIRD_PARTY: dict[str, tuple[str, ...]] = {
    "fastapi": ("gateway.api", "gateway.live", "coordinator.admin.*.routes",
                "coordinator.admin.permission", "coordinator.agents",
                "bootstrap"),
    "starlette": ("gateway.api", "coordinator.agents", "bootstrap"),
    "uvicorn": ("bootstrap",),
    "httpx": ("gateway.pipeline", "gateway.link", "coordinator.agents", "coordinator.replicas",
              "agent", "core.contracts.admission.grant", "core.contracts.agent.supervising",
              "library.install.fetch"),
    # 0.19 (D31, D32): the [kv] extra, in a tokenizer lane only.
    "tokenizers": ("router.prompts.lanes.local",),
    "jinja2": ("router.prompts.lanes.render",),
    # 1.1 (D43): the Rust KV keys and index, imported in one guarded place.
    "omnia_infer_kv": ("core.kv_keys",),
    "tomli": ("bootstrap.commands.tools", "coordinator.models", "core.home"),
}
#: L3: what chooses, starts and answers for a model ...
SERVES = ("coordinator.models", "coordinator.replicas", "coordinator.placement",
          "coordinator.gateways", "coordinator.model_manager", "gateway")
#: ... but for the gateway worker that is a program of its own, and is fetched.
FETCHED = ("gateway.workers.go",)
#: L4: our packages, outside ``src/`` too.
PACKAGES = {"omnia_infer": TREE.root,
            "omnia_ext": Path(__file__).resolve().parents[2] / "extensions" / "omnia_ext"}


def _box(module) -> str:
    return unit_of(module.dotted)


def _inside(dotted: str, places: tuple[str, ...]) -> bool:
    dotted = dotted.removeprefix(root_name() + ".")
    return any(fnmatch.fnmatch(dotted, p) or dotted.startswith(p + ".") for p in places)


# --- L1 ----------------------------------------------------------------------------------------
def wrong_way(tree: SourceTree) -> list[tuple[str, str]]:
    """``(module, what it imports)`` for each import that does not go down the line."""
    return [(module.rel.as_posix(), target) for module in tree.modules
            for target in tree.reached(module)
            if unit_of(target) != _box(module) and unit_of(target) not in EVERYWHERE
            and _box(module) in MAY and unit_of(target) not in MAY[_box(module)]]


def new_wrong_way(tree: SourceTree) -> list[str]:
    return [f"{module}: imports {target}, which is not below it" for module, target
            in wrong_way(tree) if (module, target) not in KNOWN]


# --- L2 ----------------------------------------------------------------------------------------
def third_party_out_of_place(tree: SourceTree) -> list[str]:
    bad = []
    for module in tree.modules:
        if module.on_the_worker_side:
            continue
        for imp in module.imports:
            if imp.top == root_name() or stdlib(imp.top) or imp.top.startswith("<relative>"):
                continue
            if not _inside(module.dotted, THIRD_PARTY.get(imp.top, ())):
                places = ", ".join(THIRD_PARTY.get(imp.top, ())) or "no place: name one here"
                bad.append(f"{module.rel}: imports {imp.top}, which belongs in {places}")
    return bad


# --- L3 ----------------------------------------------------------------------------------------
def serving_installing(tree: SourceTree) -> list[str]:
    return [f"{m.rel}: serves models, and imports {target}" for m in tree.modules
            if _inside(m.dotted, SERVES) and not _inside(m.dotted, FETCHED)
            for target in tree.reached(m) if _inside(target, ("library.install",))
            and not _inside(target, ("library.install.state",))]


# --- L4 ----------------------------------------------------------------------------------------
def relative_imports(tree: SourceTree) -> list[str]:
    return [f"{m.rel}:{imp.line}: a relative import; name it whole" for m in tree.modules
            for imp in m.imports if imp.top.startswith("<relative>")]


CHECKS = {"L1": new_wrong_way, "L2": third_party_out_of_place, "L3": serving_installing,
          "L4": relative_imports}


def test_every_box_has_its_line():
    assert {_box(m) for m in TREE.modules} - EVERYWHERE == set(MAY)
    assert [place for place in (*SERVES, *FETCHED)
            if TREE.module(f"{root_name()}.{place}") is None] == []


@pytest.mark.parametrize("package", sorted(PACKAGES))
def test_no_import_is_relative_in_any_package_of_ours(package):
    assert relative_imports(SourceTree(PACKAGES[package])) == []


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_the_direction_rule(rule):
    assert CHECKS[rule](TREE) == []


def test_a_wrong_way_import_leaves_the_list_once_it_is_gone():
    assert sorted(KNOWN - set(wrong_way(TREE))) == []


# --- each check fails on a planted violation ---------------------------------------------------
_VIOLATIONS = {
    "L1": {"__init__.py": "", "core/__init__.py": "",
           "core/x.py": "def f():\n    from omnia_infer.engines import base\n",
           "engines/__init__.py": "", "engines/base.py": "from omnia_infer.core import x\n",
           "gateway/__init__.py": "",
           "gateway/x.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                           "    from omnia_infer.coordinator import y\n",
           "coordinator/__init__.py": "", "coordinator/y.py": "import omnia_infer.router\n",
           "router/__init__.py": "import omnia_infer.library\n", "library/__init__.py": ""},
    "L2": {"__init__.py": "", "router/__init__.py": "", "router/x.py": "import httpx\n",
           "agent/__init__.py": "", "agent/y.py": "import httpx\nimport json\nimport psutil\n"},
    "L3": {**{f"{folder}/__init__.py": "" for folder in (
               "library/install", "library/install/state", "coordinator/models",
               "coordinator/replicas", "coordinator/placement", "coordinator/gateways", "gateway",
               "gateway/pipeline", "gateway/workers/go")},
           "library/install/engine.py": "", "library/install/state/engines.py": "",
           "coordinator/models/a.py":
               "def f():\n    from omnia_infer.library.install import engine\n",
           "coordinator/replicas/b.py": "from omnia_infer.library.install.engine import E\n",
           "coordinator/placement/c.py": "import omnia_infer.library.install.engine\n",
           "coordinator/gateways/b.py": "from omnia_infer.library.install import state, engine\n",
           "coordinator/gateways/c.py": "from omnia_infer.library.install import state, E\n",
           "coordinator/gateways/d.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                                        "    from omnia_infer.library.install.engine import E\n",
           "coordinator/model_manager.py": "from omnia_infer.library.install import E\n",
           "gateway/pipeline/e.py": "from omnia_infer.library.install.engine import E\n",
           "gateway/pipeline/f.py": "from omnia_infer.library.install.state.engines import R\n",
           "gateway/workers/go/g.py": "from omnia_infer.library.install.engine import E\n"},
    "L4": {"core/x.py": "from ..engines import base\n",
           "engines/tts/backends/say/worker/x.py":
               "def f():\n    from .....core.home import HomeLayout\n",
           "engines/tts/backends/say/engine.py": "from ..piper.engine import PiperEngine\n",
           "engines/tts/backends/say/options.py": "from . import engine\nimport os.path\n"},
}
_EXPECTED_HITS = {"L1": 3, "L2": 2, "L3": 8, "L4": 4}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_direction_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)
