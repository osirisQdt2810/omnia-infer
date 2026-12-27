"""Layer rules (L1-L3): which box of the flow may import which.

    bootstrap  >  gateway | coordinator | agent  >  router | library  >  engines  >  core  >  client

    L1  an import goes down this line only, wherever the statement sits (module level, under
        ``TYPE_CHECKING``, in a function). Boxes between two ``>`` never import each other: what
        they say to one another is in ``core/contracts/``
    L2  a third-party library is imported in its own few places, and nowhere else (an engine's
        worker side aside: it imports what its own environment holds, ``test_workers.py``)
    L3  what serves a model can never install one (D7)

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must report.
"""

from __future__ import annotations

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
    "gateway": _LOW | {"engines", "library", "router"},
    "coordinator": _LOW | {"engines", "library", "router"},
    "agent": _LOW | {"engines", "library"},
    "bootstrap": _LOW | {"agent", "coordinator", "engines", "gateway", "library", "router"},
    "cli": _LOW | {"bootstrap"},
    "__main__": {"cli"},
}
#: Outside the line: the package root and the environment knobs (``envs.py``, stdlib only).
EVERYWHERE = frozenset({"__init__", "envs"})
#: L1: imports that go the wrong way today, ``(module, what it imports)``. The list only gets
#: shorter; nothing is ever added to it.
KNOWN: frozenset[tuple[str, str]] = frozenset({
    ("coordinator/admin/api/jobs.py",
     "omnia_infer.gateway.api.dependencies"),
    ("coordinator/admin/api/library.py",
     "omnia_infer.gateway.api.dependencies"),
    ("coordinator/admin/jobs/calibrate/step.py",
     "omnia_infer.gateway.metrics"),
    ("coordinator/admin/library.py",
     "omnia_infer.gateway.metrics"),
    ("coordinator/admin/tenants.py",
     "omnia_infer.gateway.quota.gate"),
    ("coordinator/gateways/channel.py",
     "omnia_infer.gateway.metrics"),
    ("coordinator/gateways/channel.py",
     "omnia_infer.gateway.pipeline.inference"),
    ("coordinator/model_manager.py",
     "omnia_infer.agent.kv.relay"),
    ("coordinator/model_manager.py",
     "omnia_infer.agent.local.in_process"),
    ("core/contracts/agent/supervising.py",
     "omnia_infer.agent.kv.relay"),
    ("core/contracts/gateway/messages.py",
     "omnia_infer.router.request"),
    ("gateway/api/app.py",
     "omnia_infer.bootstrap.container"),
    ("gateway/api/app.py",
     "omnia_infer.coordinator.admin.api"),
    ("gateway/api/openai/models.py",
     "omnia_infer.coordinator.models.installed"),
    ("gateway/link/channel.py",
     "omnia_infer.coordinator.replicas.request_queue"),
    ("gateway/link/forwarder.py",
     "omnia_infer.coordinator.metrics"),
    ("gateway/link/forwarder.py",
     "omnia_infer.coordinator.replicas.request_queue"),
    ("gateway/pipeline/inference.py",
     "omnia_infer.coordinator.metrics"),
    ("gateway/pipeline/inference.py",
     "omnia_infer.coordinator.models.installed"),
    ("gateway/pipeline/inference.py",
     "omnia_infer.coordinator.replicas.request_queue"),
    ("gateway/workers/fleet.py",
     "omnia_infer.bootstrap.commands.node.gateway"),
    ("gateway/workers/fleet.py",
     "omnia_infer.coordinator.gateways.channel"),
    ("gateway/workers/selector.py",
     "omnia_infer.bootstrap.commands.node.gateway"),
    ("gateway/workers/worker.py",
     "omnia_infer.bootstrap.commands.node.gateway"),
    ("library/install/state/__init__.py",
     "omnia_infer.agent.host.holdings"),
})
#: L2: library -> where it may be imported, by dotted path under ``omnia_infer``.
THIRD_PARTY: dict[str, tuple[str, ...]] = {
    "fastapi": ("gateway.api", "gateway.live", "coordinator.admin.api", "coordinator.agents",
                "bootstrap"),
    "starlette": ("gateway.api", "coordinator.agents", "bootstrap"),
    "uvicorn": ("bootstrap",),
    "httpx": ("gateway.pipeline", "gateway.link", "coordinator.agents", "coordinator.replicas",
              "agent", "core.contracts.agent.supervising", "library.install.fetch"),
    # 0.19 (D31, D32): the [kv] extra, in a tokenizer lane only.
    "tokenizers": ("router.prompts.local",),
    "jinja2": ("router.prompts.render",),
    # 1.1 (D43): the Rust KV keys and index, imported in one guarded place.
    "omnia_infer_kv": ("core.kv_keys",),
    "tomli": ("bootstrap.commands.tools", "coordinator.models", "core.home"),
}
#: L3: the module that loads whatever is installed.
SERVES = "coordinator/models/installed.py"


def _box(module) -> str:
    return unit_of(module.dotted)


def _inside(dotted: str, places: tuple[str, ...]) -> bool:
    return any(dotted == p or dotted.startswith(p + ".") for p in places)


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
        dotted = module.dotted.split(".", 1)[-1]
        for imp in module.imports:
            if imp.top == root_name() or stdlib(imp.top) or imp.top.startswith("<relative>"):
                continue
            if not _inside(dotted, THIRD_PARTY.get(imp.top, ())):
                places = ", ".join(THIRD_PARTY.get(imp.top, ())) or "no place: name one here"
                bad.append(f"{module.rel}: imports {imp.top}, which belongs in {places}")
    return bad


# --- L3 ----------------------------------------------------------------------------------------
def serving_installing(tree: SourceTree) -> list[str]:
    return [f"{m.rel}: names EngineInstaller" for m in tree.modules
            if m.rel.as_posix() == SERVES and "EngineInstaller" in m.text]


CHECKS = {"L1": new_wrong_way, "L2": third_party_out_of_place, "L3": serving_installing}


def test_every_box_has_its_line():
    assert {_box(m) for m in TREE.modules} - EVERYWHERE == set(MAY)
    assert (TREE.root / SERVES).is_file()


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
    "L3": {"__init__.py": "", "coordinator/__init__.py": "", "coordinator/models/__init__.py": "",
           SERVES: "EngineInstaller = None\n"},
}
_EXPECTED_HITS = {"L1": 3, "L2": 2, "L3": 1}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_direction_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)
