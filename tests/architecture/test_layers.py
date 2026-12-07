"""The dependency layering (§3, D1-D8): a higher layer may import a lower one, never the other
way. A cycle, or a low-level package reaching up, is how "the engine knows about the API" slips
in a line at a time; this test fails the build the day it does.

Checked on module-level imports only (a function-local import, like ``devices.registry.detect``'s
deferred ``import omnia_infer.devices.probes``, is a deliberate runtime wiring choice, not a layering
fact) and skips anything inside ``if TYPE_CHECKING:`` — a type-only reference costs nothing at
import time, so it is exempt from the layer order the same way ``engines/`` exempts its type
hints onto ``ServedModel``/``Device``/``EngineEnv`` without a runtime dependency on their layers.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Optional

import pytest

import omnia_infer

SOURCE = Path(omnia_infer.__file__).resolve().parent

#: Lower index = more foundational. A package may import its own layer or any EARLIER one.
#:
#: ``home`` and ``auth`` hold nothing but stdlib (hand-rolled TOML/JSON, hashlib) so they sit at
#: the foundation beside ``config``/``environment``/``devices``; ``install``'s own layer sits
#: above ``serving`` because it reuses ``serving.process``'s generic process utilities
#: (``FailureOutput``, ``LibraryPath``) to verify a freshly installed binary actually runs — a
#: narrow, one-directional reuse of process plumbing, not a reach into request-serving logic.
LAYERS: tuple[frozenset[str], ...] = (
    frozenset({"core", "config", "devices", "forms", "auth"}),
    frozenset({"inference.engines"}),
    frozenset({"inference.catalog"}),
    frozenset({"inference.install", "inference.serving"}),
    frozenset({"services"}),
    frozenset({"api"}),
    frozenset({"bootstrap"}),
    frozenset({"cli", "__main__"}),
)
#: Package -> its layer index, for every package the order above covers.
LAYER_OF: dict[str, int] = {name: i for i, layer in enumerate(LAYERS) for name in layer}

#: ``workers/`` is a child process's own entry point, not part of the server's layer chain: it
#: may import stdlib, third-party ML libraries, the wire schemas (``omnia_infer_client``), and
#: itself — never a server-side package, or a worker started on an old client/server pin would
#: break on an import that did not exist when it was pinned.
#: Packages that only group units: a module's unit is their second-level package.
_GROUPING = frozenset({"inference", "server"})
WORKERS_ALLOWED = frozenset({"core", "workers"})


def _top_package(path: Path) -> Optional[str]:
    rel = path.relative_to(SOURCE.parent).with_suffix("")
    parts = rel.parts
    if len(parts) < 2:
        return None  # omnia_infer/__init__.py itself, or a stray top-level module
    if parts[1] in _GROUPING and len(parts) > 3:
        return f"{parts[1]}.{parts[2]}"
    return parts[1]


def _type_checking_node_ids(tree: ast.Module) -> set[int]:
    """Every node inside an ``if TYPE_CHECKING:`` block (its own test included)."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        is_type_checking = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
            isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")
        if is_type_checking:
            ids.update(id(child) for child in ast.walk(node))
    return ids


def _module_level_omnia_imports(path: Path) -> list[str]:
    """Every ``omnia_infer.<pkg>`` this module imports at module level, outside TYPE_CHECKING."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = _type_checking_node_ids(tree)
    found = []
    for node in tree.body:
        if id(node) in skip:
            continue
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        else:
            continue
        for dotted in names:
            parts = dotted.split(".")
            if parts[0] == "omnia_infer" and len(parts) > 2 and parts[1] in _GROUPING:
                found.append(f"{parts[1]}.{parts[2]}")
            elif parts[0] == "omnia_infer" and len(parts) > 1:
                found.append(parts[1])
    return found


SOURCE_FILES = sorted(p for p in SOURCE.rglob("*.py") if "__pycache__" not in p.parts)


@pytest.mark.parametrize("path", SOURCE_FILES, ids=lambda p: str(p.relative_to(SOURCE.parent)))
def test_a_package_only_imports_an_earlier_layer(path: Path):
    this_pkg = _top_package(path)
    if this_pkg is None or this_pkg not in LAYER_OF:
        pytest.skip(f"{this_pkg!r} is not part of the layered server (e.g. workers/, presets/)")
    this_layer = LAYER_OF[this_pkg]
    for imported in _module_level_omnia_imports(path):
        if imported == this_pkg or imported not in LAYER_OF:
            continue
        imported_layer = LAYER_OF[imported]
        assert imported_layer <= this_layer, (
            f"{path.relative_to(SOURCE.parent)} (layer {this_layer}, {this_pkg!r}) imports "
            f"{imported!r} (layer {imported_layer}) at module level — a lower layer may not "
            "depend on a higher one")


def test_engines_never_imports_the_layers_built_on_it():
    """D1-D8's own rule, named directly: the stateless ``Engine`` ABC must stay servable by a
    CLI, a test, or the real gateway alike, with nothing above it imported back in."""
    forbidden = frozenset({"api", "services", "serving", "install", "bootstrap", "cli"})
    for path in SOURCE_FILES:
        if _top_package(path) != "inference.engines":
            continue
        hit = forbidden & set(_module_level_omnia_imports(path))
        assert not hit, f"{path.relative_to(SOURCE.parent)} imports {sorted(hit)}"


WORKER_FILES = sorted(p for p in SOURCE_FILES if _top_package(p) == "workers")


@pytest.mark.parametrize("path", WORKER_FILES, ids=lambda p: str(p.relative_to(SOURCE.parent)))
def test_a_worker_imports_only_forms_and_its_own_kind(path: Path):
    stray = [name for name in _module_level_omnia_imports(path) if name not in WORKERS_ALLOWED]
    assert not stray, (
        f"{path.relative_to(SOURCE.parent)} imports {stray} — a worker process is started by a "
        "pinned lock that may predate a server-side change, so it must not depend on one")


def test_api_never_imports_serving_directly():
    """``api`` reaches a worker only through ``services`` (§3.2): a route that imported
    ``serving`` itself would have its own copy of what a worker is, not one seam for it."""
    for path in SOURCE_FILES:
        if _top_package(path) != "api":
            continue
        hit = "inference.serving" in _module_level_omnia_imports(path)
        assert not hit, f"{path.relative_to(SOURCE.parent)} imports serving directly"


def test_fastapi_is_imported_only_in_api_and_bootstrap():
    """§3.2's own rule, named directly: FastAPI is an HTTP-layer concern, never a service's or
    a catalog's own — a service that imported it could not be driven from the CLI without one."""
    allowed = {"api", "bootstrap"}
    for path in SOURCE_FILES:
        pkg = _top_package(path)
        if pkg in allowed or pkg is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = _type_checking_node_ids(tree)
        for node in tree.body:
            if id(node) in skip:
                continue
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module] if isinstance(node, ast.ImportFrom) and node.module
                    else [])
            hit = any(name == "fastapi" or name.startswith("fastapi.") for name in names)
            assert not hit, f"{path.relative_to(SOURCE.parent)} imports fastapi"


def test_selection_service_has_no_engine_installer():
    """§2.6's own separation, named directly: preparing an engine's environment and choosing a
    model are different jobs (D7) — ``SelectionService`` must never be ABLE to install one."""
    path = SOURCE / "services" / "admin" / "selection_service.py"
    assert "EngineInstaller" not in path.read_text(encoding="utf-8")


def _imports_bootstrap_anywhere(path: Path) -> bool:
    """Every ``omnia_infer.bootstrap`` import this module has, INCLUDING one that only sits
    inside ``if TYPE_CHECKING:`` (unlike :func:`_module_level_omnia_imports`, which is for the
    generic layer-order check above — a type-only reference costs nothing at runtime, so that
    one rightly exempts it; this one is strict on purpose, see the test that uses it)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        else:
            continue
        if any(name == "omnia_infer.bootstrap" or name.startswith("omnia_infer.bootstrap.")
              for name in names):
            return True
    return False


def test_services_never_names_bootstrap_even_under_type_checking():
    """A review's own finding, named directly: ``services`` depends on
    ``services.pool_builder.WorkerPoolBuilder`` (a ``Protocol``), never on
    ``bootstrap.WorkerPoolFactory`` itself — not even as a ``TYPE_CHECKING``-only forward
    reference, which the generic layering check above does not catch (a type-only import costs
    nothing at runtime, so it is exempt there) but still means a human — or a Protocol's own
    structural check — has to look two layers up to find the shape "services" leans on."""
    for path in SOURCE_FILES:
        if _top_package(path) != "services":
            continue
        assert not _imports_bootstrap_anywhere(path), (
            f"{path.relative_to(SOURCE.parent)} imports bootstrap")
