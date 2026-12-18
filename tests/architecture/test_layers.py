"""Layer rules (L1-L17): a higher layer may import a lower one, never the other way. A cycle, or
a low-level package reaching up, is how "the engine knows about the API" slips in a line at a
time; these checks fail the build the day it does.

A module's unit is its top-level package; for the grouping packages ``inference`` and
``server``, their second-level package. ``workers/`` is outside the chain (``test_workers.py``),
and so is ``client/``, the API contract every layer may import and which imports none of them
(``test_client.py``).

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must
report.
"""

from __future__ import annotations

import pytest

from tests.architecture.source_tree import (
    DEFERRED,
    MODULE,
    TYPE_CHECKING,
    SourceTree,
    root_name,
    stdlib,
    synthetic_tree,
    unit_of,
)

TREE = SourceTree()

#: Lower index = more foundational. A unit may import its own unit or an EARLIER layer (L1).
LAYERS: tuple[frozenset[str], ...] = (
    frozenset({"core"}),
    frozenset({"devices", "inference.bench"}),  # bench: a client of any endpoint
    frozenset({"inference.engines", "inference.catalog",  # catalog may import engines
               "inference.agents"}),  # the node-agent seam: never serving or the gateway
    frozenset({"inference.install", "inference.serving"}),  # siblings, never each other
    frozenset({"server.services"}),
    frozenset({"server.api"}),
    frozenset({"server.bootstrap"}),
    frozenset({"cli", "__main__"}),
)
LAYER_OF = {unit: index for index, layer in enumerate(LAYERS) for unit in layer}
#: Units outside the chain that every layer may import: the package root, the API contract and
#: the env knobs (``envs.py``, stdlib only: ``tests/test_envs.py``).
SHARED = frozenset({"__init__", "client", "envs"})
EVERYWHERE = (MODULE, TYPE_CHECKING, DEFERRED)
#: Strict rules (every import, wherever it sits): unit -> the units it may import (L2-L7).
ONLY = {
    "core": {"core"},                                                        # L2
    "devices": {"core", "devices"},                                          # L3
    "inference.engines": {"core", "devices", "inference.engines"},          # L4
    "inference.catalog": {"core", "devices", "inference.engines",           # L5
                          "inference.catalog"},
    "inference.bench": {"core", "inference.bench"},                          # L3b
    "inference.agents": {"core", "devices", "inference.engines",            # L5b
                         "inference.agents"},
}
NEVER = {
    "inference.install": {"inference.serving"},                              # L6
    "inference.serving": {"inference.install"},                              # L6
    "server.services": {"server.api", "server.bootstrap", "cli"},            # L7
}
#: Allowlisted reaches outside a layer, ``(module, target)``: none since 1.1, when the catalog's
#: Kokoro pins became its own generated ``entries/weights.py`` (D39).
ALLOWED: set[tuple[str, str]] = set()
#: L9: where each third-party library may be imported, by unit or module path prefix.
THIRD_PARTY = {
    "fastapi": ("server.api", "server.bootstrap"),
    "uvicorn": ("server.bootstrap",),
    "starlette": ("server.api", "server.bootstrap"),
    "httpx": ("inference.serving", "inference.agents", "inference.install.fetch",
              "server.api.routes.openai.stream_relay"),
    # 0.19 (D31, D32): the [kv] extra, in a tokenizer lane only (an embeddings worker runs in
    # its engine's own venv, its own tokenizer beside it).
    "tokenizers": ("inference.serving.prompts.local", "workers.embeddings"),
    "jinja2": ("inference.serving.prompts.render",),
    # 1.1 (D43): the Rust KV keys and index, imported in one guarded place.
    "omnia_infer_kv": ("core.kv_keys",),
}
#: L12: the only places that may name ``LocalAgent``: its own unit, the coordinator, which
#: builds the in-process agent in one place, and the agent process's composition root.
LOCAL_AGENT_BUILDERS = ("inference/agents/", "inference/serving/model_manager.py",
                        "server/bootstrap/commands/node/agent.py")
#: L13: the router is pure: it reaches only these (and the stdlib), so it tests on its own.
ROUTING = "inference/serving/routing/"
ROUTING_REACH = ("core", "client", "inference.serving.routing")
#: L14: the two sides of the agent protocol, which meet only on the wire.
AGENT_SIDES = {"inference/agents/coordinator/": "inference.agents.host",
               "inference/agents/host/": "inference.agents.coordinator"}
#: L10: packages that only group units.
#: L15: the gateway's side of the route table and of the quotas: what never names the
#: coordinator (D20, D24).
GATEWAY = ("inference/serving/routing/", "inference/serving/quota/",
           "server/services/inference.py", "server/api/routes/openai/",
           "inference/serving/gateway/", "server/services/gateway/resolver.py",
           "server/api/gateway_worker.py", "server/bootstrap/commands/node/gateway.py")
#: ... below these (the coordinator, its quota ledger, its KV event feed, placement, the
#: agents) ...
COORDINATOR = ("inference.serving.model_manager", "inference.serving.publisher",
               "inference.serving.scheduling", "inference.serving.ledger",
               "inference.serving.kv_feed", "inference.serving.broker", "inference.agents")
#: L16: the gateway's quota side and fair admission are pure too: what each may reach besides
#: the stdlib (wherever the import sits).
PURE = {"inference/serving/quota/": ("core", "client", "inference.serving.quota"),
        "inference/serving/replicas/fairness.py": ()}
#: L17 (0.19): a prompt's tokens: what the prompts package may reach besides the stdlib and its
#: two extras (L9), wherever the import sits (it never names the coordinator, L15).
PROMPTS = "inference/serving/prompts/"
PROMPTS_REACH = ("core", "client", "inference.engines.kv", "inference.serving.routing",
                 "inference.serving.prompts")
PROMPTS_EXTRAS = frozenset({"tokenizers", "jinja2"})
#: ... nor this package's root, which re-exports the coordinator.
SERVING_ROOT = "inference.serving"
GROUPING_INITS = ("inference/__init__.py", "server/__init__.py",
                  "server/api/routes/__init__.py")


def _unit(module) -> str:
    return unit_of(module.dotted)


def _allowed(module, target: str) -> bool:
    return (module.rel.as_posix(), target) in ALLOWED


# --- L1 ----------------------------------------------------------------------------------------
def upward_imports(tree: SourceTree) -> list[str]:
    bad = []
    for module in tree.modules:
        layer = LAYER_OF.get(_unit(module))
        if layer is None:
            continue
        for target in tree.reached(module, MODULE):
            other = LAYER_OF.get(unit_of(target))
            if other is not None and other > layer and unit_of(target) != _unit(module):
                bad.append(f"{module.rel}: imports {target} (layer {other}) at module level "
                           f"from layer {layer}")
    return bad


# --- L2-L7 -------------------------------------------------------------------------------------
def strict_unit_rules(tree: SourceTree) -> list[str]:
    bad = []
    for module in tree.modules:
        unit = _unit(module)
        for target in tree.reached(module, *EVERYWHERE):
            reached = unit_of(target)
            if _allowed(module, target) or reached in SHARED:
                continue
            if unit in ONLY and reached not in ONLY[unit]:
                bad.append(f"{module.rel}: {unit} may not import {target}")
            if reached in NEVER.get(unit, ()):
                bad.append(f"{module.rel}: {unit} never imports {target}")
        if module.package_parts[:2] == ("devices", "machine"):
            stray = [t for t in tree.reached(module, *EVERYWHERE)
                     if unit_of(t) not in {"core", *SHARED}
                     and not t.startswith("omnia_infer.devices.machine")]
            bad += [f"{module.rel}: devices/machine imports only core, not {t}" for t in stray]
    return bad


# --- L8 ----------------------------------------------------------------------------------------
def api_reaching_inference(tree: SourceTree) -> list[str]:
    return [f"{m.rel}: server.api reaches {t} at module level; go through services"
            for m in tree.modules if _unit(m) == "server.api"
            for t in tree.reached(m, MODULE) if t.startswith("omnia_infer.inference.")]


# --- L9 ----------------------------------------------------------------------------------------
def third_party_out_of_place(tree: SourceTree) -> list[str]:
    bad = []
    for module in tree.modules:
        dotted = module.dotted.split(".", 1)[-1]
        for imp in module.imports:
            places = THIRD_PARTY.get(imp.top)
            if places is not None and not any(
                    _unit(module) == p or dotted == p or dotted.startswith(p + ".")
                    for p in places):
                bad.append(f"{module.rel}: imports {imp.top}, which belongs in "
                           f"{', '.join(places)} only")
    return bad


# --- L10 ---------------------------------------------------------------------------------------
def grouping_imports(tree: SourceTree) -> list[str]:
    return [f"{m.rel}: a grouping package imports nothing" for m in tree.modules
            if m.rel.as_posix() in GROUPING_INITS and m.imports]


# --- L11 ---------------------------------------------------------------------------------------
def serving_installing(tree: SourceTree) -> list[str]:
    """Preparing an engine's environment and serving a model are different jobs (D7):
    ``InstalledModels``, which loads whatever is installed, must never be ABLE to install."""
    return [f"{m.rel}: names EngineInstaller" for m in tree.modules
            if m.rel.as_posix() == "server/services/installed_models.py"
            and "EngineInstaller" in m.text]


# --- L12 ---------------------------------------------------------------------------------------
def local_agent_outside_the_coordinator(tree: SourceTree) -> list[str]:
    """The coordinator talks to a ``NodeAgent``; which one is built is decided in ONE place
    (``ModelManager``, given a factory for any other), so a remote agent replaces it there and
    nowhere else. An agent process builds its own, in its composition root."""
    local = root_name() + ".inference.agents.local"
    return [f"{m.rel}: imports {target}; only ModelManager (and the agent process's root) "
            "builds the in-process agent"
            for m in tree.modules
            if not m.rel.as_posix().startswith(LOCAL_AGENT_BUILDERS)
            for imp in m.imports for target in imp.targets
            if target.endswith(".LocalAgent") or target == local
            or target.startswith(local + ".")]


# --- L13 ---------------------------------------------------------------------------------------
def routing_purity(tree: SourceTree) -> list[str]:
    """The router reads the gateway's counts and the request, nothing else: wherever an import
    sits, it reaches only the stdlib, ``core``, ``client`` and the router itself (never httpx,
    the replicas or an agent)."""
    root = root_name()
    allowed = tuple(f"{root}.{unit}" for unit in ROUTING_REACH)
    bad = []
    for module in tree.modules:
        if not module.rel.as_posix().startswith(ROUTING):
            continue
        for imp in module.imports:
            target = imp.targets[0]
            if target.startswith("<relative>"):
                bad.append(f"{module.rel}:{imp.line}: routing uses a relative import; write it "
                           "absolute, so its reach can be checked")
            elif imp.top == root:
                if not any(target == a or target.startswith(a + ".") for a in allowed):
                    bad.append(f"{module.rel}: routing imports {target}; it reaches only "
                               f"{', '.join(ROUTING_REACH)}")
            elif not stdlib(imp.top):
                bad.append(f"{module.rel}: routing imports {imp.top}; it is stdlib only")
    return bad


# --- L14 ---------------------------------------------------------------------------------------
def agent_sides_apart(tree: SourceTree) -> list[str]:
    """The coordinator's side of the agent protocol and an agent process's side never import
    each other, wherever the statement sits: what one says the other reads off the wire, so
    either can be replaced by another implementation (D16)."""
    root = root_name()
    bad = []
    for module in tree.modules:
        side = next((s for s in AGENT_SIDES if module.rel.as_posix().startswith(s)), None)
        if side is None:
            continue
        other = f"{root}.{AGENT_SIDES[side]}"
        bad += [f"{module.rel}: imports {imp.targets[0]}; the two agent sides meet only on "
                "the wire" for imp in module.imports
                if any(t == other or t.startswith(other + ".") for t in imp.targets)]
    return bad


# --- L15 ---------------------------------------------------------------------------------------
def gateway_apart_from_the_coordinator(tree: SourceTree) -> list[str]:
    """The gateway reads routes only through the route table (``RouteTableSource``): wherever an
    import sits, the router, the ``/v1`` service and its routes never name the coordinator,
    placement or the agents, nor the ``inference.serving`` root that re-exports them, so the
    coordinator can move to another process (0.18) without touching them. The one module on
    both sides until then is ``inference/serving/replicas/pool.py``."""
    root = root_name()
    never = tuple(f"{root}.{name}" for name in COORDINATOR)
    package = f"{root}.{SERVING_ROOT}"
    bad = []
    for module in tree.modules:
        if not module.rel.as_posix().startswith(GATEWAY):
            continue
        for imp in module.imports:
            hit = any(t == n or t.startswith(n + ".") for t in imp.targets for n in never)
            if hit or imp.targets[0] == package:
                bad.append(f"{module.rel}: imports {imp.targets[0]}; the gateway reads the "
                           "coordinator only through the route table")
    return bad


# --- L16 ---------------------------------------------------------------------------------------
def quota_and_fairness_purity(tree: SourceTree) -> list[str]:
    """The gateway's quota side (``inference/serving/quota/``) reaches only the stdlib,
    ``core``, ``client`` and itself, and fair admission (``replicas/fairness.py``) only the
    stdlib, wherever an import sits: each tests on its own, and the quota side can move to a
    gateway process of its own (0.18)."""
    root = root_name()
    bad = []
    for module in tree.modules:
        rel = module.rel.as_posix()
        prefix = next((p for p in PURE if rel.startswith(p)), None)
        if prefix is None:
            continue
        allowed = tuple(f"{root}.{unit}" for unit in PURE[prefix])
        for imp in module.imports:
            target = imp.targets[0]
            if target.startswith("<relative>"):
                bad.append(f"{rel}:{imp.line}: a relative import; write it absolute")
            elif imp.top == root:
                if not any(target == a or target.startswith(a + ".") for a in allowed):
                    bad.append(f"{rel}: imports {target}; it reaches only "
                               f"{', '.join(PURE[prefix]) or 'the stdlib'}")
            elif not stdlib(imp.top):
                bad.append(f"{rel}: imports {imp.top}; it is stdlib only")
    return bad


# --- L17 ---------------------------------------------------------------------------------------
def prompts_reach(tree: SourceTree) -> list[str]:
    """The prompts package (0.19, D31) reaches only the stdlib, its two extras, ``core``,
    ``client``, the KV keys, the router and itself, wherever an import sits: a tokenizer lane
    imports it in a process of its own, and the gateway's side never meets the coordinator."""
    root = root_name()
    allowed = tuple(f"{root}.{unit}" for unit in PROMPTS_REACH)
    bad = []
    for module in tree.modules:
        rel = module.rel.as_posix()
        if not rel.startswith(PROMPTS):
            continue
        for imp in module.imports:
            target = imp.targets[0]
            if imp.top == root:
                if not any(target == a or target.startswith(a + ".") for a in allowed):
                    bad.append(f"{rel}: imports {target}; it reaches only "
                               f"{', '.join(PROMPTS_REACH)}")
            elif not stdlib(imp.top) and imp.top not in PROMPTS_EXTRAS:
                bad.append(f"{rel}: imports {imp.top}; it is stdlib and its extras only")
    return bad


CHECKS = {"L1": upward_imports, "L2-L7": strict_unit_rules, "L8": api_reaching_inference,
          "L9": third_party_out_of_place, "L10": grouping_imports, "L11": serving_installing,
          "L12": local_agent_outside_the_coordinator, "L13": routing_purity,
          "L14": agent_sides_apart, "L15": gateway_apart_from_the_coordinator,
          "L16": quota_and_fairness_purity, "L17": prompts_reach}


def test_every_unit_has_a_layer():
    units = {_unit(m) for m in TREE.modules} - SHARED - {"workers", "inference", "server"}
    assert units - set(LAYER_OF) == set()


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_the_layer_rule(rule):
    assert CHECKS[rule](TREE) == []


# --- each check fails on a planted violation ---------------------------------------------------
_VIOLATIONS = {
    "L1": {"__init__.py": "", "core/__init__.py": "",
           "core/x.py": "from omnia_infer.server.api import app\n",
           "server/__init__.py": "", "server/api/__init__.py": "", "server/api/app.py": ""},
    "L2-L7": {"__init__.py": "", "core/__init__.py": "",
              "core/x.py": "def f():\n    from omnia_infer.devices import probe\n",
              "devices/__init__.py": "", "devices/machine/__init__.py": "",
              "devices/machine/host.py": "from omnia_infer.devices import probe\n",
              "inference/__init__.py": "", "inference/install/__init__.py": "",
              "inference/install/a.py": "from typing import TYPE_CHECKING\n"
                                        "if TYPE_CHECKING:\n"
                                        "    from omnia_infer.inference.serving import b\n",
              "inference/bench/__init__.py": "",
              "inference/bench/x.py": "from omnia_infer.server.api import app\n",
              "inference/agents/__init__.py": "",
              "inference/agents/x.py": "from omnia_infer.inference.serving import b\n",
              "server/__init__.py": "", "server/services/__init__.py": "",
              "server/services/c.py": "import omnia_infer.cli\n"},
    "L8": {"__init__.py": "", "server/__init__.py": "", "server/api/__init__.py": "",
           "server/api/r.py": "from omnia_infer.inference.serving import ModelManager\n"},
    "L9": {"__init__.py": "", "core/__init__.py": "", "core/x.py": "import httpx\n",
           "server/__init__.py": "", "server/services/__init__.py": "",
           "server/services/y.py": "def f():\n    import uvicorn\n"},
    "L10": {"__init__.py": "", "inference/__init__.py": "import os\n"},
    "L11": {"__init__.py": "", "server/services/installed_models.py": "EngineInstaller = None\n"},
    "L12": {"__init__.py": "", "inference/__init__.py": "", "inference/agents/__init__.py":
            "from omnia_infer.inference.agents.local import LocalAgent\n",
            "inference/agents/local.py": "class LocalAgent:\n    pass\n",
            "inference/serving/__init__.py": "",
            "inference/serving/model_manager.py":
                "from omnia_infer.inference.agents import LocalAgent\n",
            "inference/serving/z.py": "def f():\n    import omnia_infer.inference.agents.local\n",
            "server/__init__.py": "", "server/services/__init__.py": "",
            "server/services/x.py": "from omnia_infer.inference.agents import (\n"
                                    "    NodeAgent,\n    LocalAgent,\n)\n"},
    "L13": {"__init__.py": "", "inference/__init__.py": "", "inference/serving/__init__.py": "",
            "inference/serving/routing/__init__.py": "",
            "inference/serving/routing/x.py":
                "import json\nimport httpx\nfrom omnia_infer.core.registry import Registry\n"
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                "    from omnia_infer.inference.serving.replicas.pool import WorkerPool\n",
            "inference/serving/routing/y.py":
                "from omnia_infer.inference.serving.routing import x\n",
            "inference/serving/z.py": "import httpx\n"},
    "L14": {"__init__.py": "", "inference/__init__.py": "", "inference/agents/__init__.py": "",
            "inference/agents/protocol.py": "",
            "inference/agents/coordinator/__init__.py": "",
            "inference/agents/coordinator/a.py":
                "from omnia_infer.inference.agents import protocol\n"
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                "    from omnia_infer.inference.agents.host.b import B\n",
            "inference/agents/host/__init__.py": "",
            "inference/agents/host/b.py":
                "def f():\n    import omnia_infer.inference.agents.coordinator.a\n"},
    "L15": {"__init__.py": "", "inference/__init__.py": "", "inference/serving/__init__.py": "",
            "inference/serving/routing/__init__.py": "",
            "inference/serving/routing/x.py":
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                "    from omnia_infer.inference.serving.model_manager import ModelManager\n",
            "server/__init__.py": "", "server/services/__init__.py": "",
            "server/services/inference.py":
                "from omnia_infer.inference.serving import QueueFull\n"
                "from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout\n",
            "server/api/__init__.py": "", "server/api/routes/__init__.py": "",
            "server/api/routes/openai/__init__.py": "",
            "server/api/routes/openai/chat.py":
                "def f():\n    import omnia_infer.inference.agents.node\n",
            "server/services/other.py": "from omnia_infer.inference.serving import X\n",
            "inference/serving/quota/__init__.py": "",
            "inference/serving/quota/gate.py":
                "def f():\n    from omnia_infer.inference.serving.ledger import QuotaLedger\n"},
    "L16": {"__init__.py": "", "inference/__init__.py": "", "inference/serving/__init__.py": "",
            "inference/serving/quota/__init__.py": "",
            "inference/serving/quota/gate.py":
                "import httpx\nfrom omnia_infer.core.wire import ProtoJson\n"
                "from omnia_infer.inference.serving.quota import terms\n"
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                "    from omnia_infer.inference.serving.replicas.pool import WorkerPool\n",
            "inference/serving/replicas/__init__.py": "",
            "inference/serving/replicas/fairness.py":
                "import heapq\nfrom omnia_infer.core.errors import ConfigError\n",
            "inference/serving/replicas/pool.py": "import httpx\n"},
    "L17": {"__init__.py": "", "inference/__init__.py": "", "inference/serving/__init__.py": "",
            "inference/serving/prompts/__init__.py": "",
            "inference/serving/prompts/x.py":
                "import httpx\nimport json\nfrom omnia_infer.core.wire import ProtoJson\n"
                "def f():\n    import tokenizers\n"
                "    from omnia_infer.inference.serving.model_manager import ModelManager\n"},
}
_EXPECTED_HITS = {"L1": 1, "L2-L7": 6, "L8": 1, "L9": 2, "L10": 1, "L11": 1, "L12": 2,
                  "L13": 2, "L14": 2, "L15": 4, "L16": 3, "L17": 2}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_layer_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_every_layer_may_import_the_client(rule, tmp_path):
    """Even the strictest units (``core``, ``devices``) take the shared schemas and error codes
    from ``client/``: no layer check reports it."""
    importer = "from omnia_infer.client.schemas.values import Mode\n"
    tree = synthetic_tree(tmp_path, {
        "__init__.py": "", "client/__init__.py": "", "client/schemas/__init__.py": "",
        "client/schemas/values.py": "", "core/__init__.py": "", "core/x.py": importer,
        "devices/__init__.py": "", "devices/machine/__init__.py": "",
        "devices/machine/host.py": importer, "inference/__init__.py": "",
        "inference/engines/__init__.py": "", "inference/engines/base.py": importer})
    assert CHECKS[rule](tree) == []


def test_a_relative_import_in_routing_is_named_as_one(tmp_path):
    """L13 checks a dotted name, so a relative import is reported for what it is, not as a
    third-party one."""
    tree = synthetic_tree(tmp_path, {
        "__init__.py": "", "inference/__init__.py": "", "inference/serving/__init__.py": "",
        "inference/serving/routing/__init__.py": "",
        "inference/serving/routing/x.py": "from . import y\n",
        "inference/serving/routing/y.py": ""})
    assert [line.replace("\\", "/") for line in routing_purity(tree)] == [
        "inference/serving/routing/x.py:1: routing uses a relative import; write it absolute, "
        "so its reach can be checked"]
