"""Worker rules (W1-W7): an engine's folder has two halves, and one of them runs in the engine's own
environment, which holds none of the gateway's packages.

    W1  the worker side (every ``worker/`` folder under ``engines/``) imports only itself,
        ``client/``, the files of ``core/`` that :data:`SHARED` names and its own engine's
        ``options.py``; never the gateway's libraries
    W2  nothing else imports a ``worker/`` folder
    W3  every ``__init__.py`` on the way to a ``worker/`` folder imports nothing: it is copied too
    W4  the class an engine names as its worker is there, whole, and told what it takes
    W5  every copied file imports in an interpreter that has no packages at all
    W6  ``engines/worker/`` holds what every engine of ours runs on; what only some use is in a
        folder of it, and has more than one user
    W7  what a worker imports, itself or through the shared worker files it uses, is in each lock of
        its engine: a package that is missing is found here, not by the first request

What is copied is one rule, ``WorkerPackage.files``: these tests read it, they do not repeat it.
W1 to W3, W6 and W7 are functions over a :class:`~tests.architecture.source_tree.SourceTree`; each
is run once on the real tree and once on a synthetic tree with a planted violation, which it must
report.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.devices import Device
from omnia_infer.engines.base import WorkerEngine
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.run import read_settings
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.install.env.worker_package import WorkerPackage
from tests.architecture.source_tree import (
    DEFERRED,
    MODULE,
    SOURCE,
    Module,
    SourceTree,
    root_name,
    stdlib,
    synthetic_tree,
)

TREE = SourceTree()
#: W1: what a worker may import from ``omnia_infer`` besides worker code.
SHARED = ("omnia_infer.client", "omnia_infer.core.file_names", "omnia_infer.core.multipart_form")
#: W1: what a worker never imports, wherever the statement sits.
GATEWAY_ONLY = frozenset({"fastapi", "httpx", "starlette", "uvicorn"})


def _on_the_worker_side(dotted: str) -> bool:
    parts = dotted.split(".")[1:]
    return parts[:1] == ["engines"] and "worker" in parts


# --- W1 ----------------------------------------------------------------------------------------
def worker_reach(tree: SourceTree) -> list[str]:
    bad = []
    for module in (m for m in tree.modules if m.on_the_worker_side):
        parts = module.dotted.split(".")
        own = ".".join((*parts[:parts.index("worker")], "options")) if "worker" in parts else ""
        for target in tree.reached(module):
            if not (_on_the_worker_side(target) or target == own
                    or any(target == ok or target.startswith(ok + ".") for ok in SHARED)):
                bad.append(f"{module.rel}: a worker imports {target}")
        bad += [f"{module.rel}: a worker imports {imp.top}" for imp in module.imports
                if imp.top in GATEWAY_ONLY]
    return bad


# --- W2 ----------------------------------------------------------------------------------------
def reaching_into_workers(tree: SourceTree) -> list[str]:
    return [f"{m.rel}: imports {t}" for m in tree.modules if not m.on_the_worker_side
            for t in tree.reached(m) if _on_the_worker_side(t)]


# --- W3 ----------------------------------------------------------------------------------------
def inits_on_the_way(tree: SourceTree) -> list[str]:
    folders = {tree.root, tree.root / "core"}
    for package in tree.packages:
        parts = tree.package_parts(package)
        if parts[:1] == ("engines",) and parts[-1] == "worker":
            folders.update(p for p in (package, *package.parents) if p.is_relative_to(tree.root))
    # an engine's own worker/ may export its class; a kind's, which every engine passes, may not
    return [f"{m.rel}: is on the way to a worker, and imports something" for m in tree.modules
            if m.is_init and m.path.parent in folders and m.imports
            and not (len(m.package_parts) == 5 and m.package_parts[-1] == "worker")]




# --- W6 ----------------------------------------------------------------------------------------
def parts_of_one_engine(tree: SourceTree) -> list[str]:
    """Each module in a folder of ``engines/worker/``: do the workers of two engines reach it?"""
    bad = []
    for part in (m for m in tree.modules if m.parts[:2] == ("engines", "worker")
                 and len(m.parts) > 3 and not m.is_init):
        users = {m.parts[3] for m in tree.modules if part.dotted in tree.reached(m)
                 and m.parts[2:3] == ("backends",)}
        if len(users) < 2:
            bad.append(f"{part.rel}: used by {', '.join(users) or 'no engine'}: the folder of its "
                       "one user is its place")
    return bad


# --- W7 ----------------------------------------------------------------------------------------
#: A distribution whose name says nothing of what it is imported as.
SOLD_AS = {"PIL": "pillow"}


def _can_do_without(module: Module) -> set[str]:
    """The packages whose ``ImportError`` ``module`` catches."""
    return {name.split(".")[0] for node in ast.walk(module.tree) if isinstance(node, ast.Try)
            and any(h.type and "ImportError" in ast.unparse(h.type) for h in node.handlers)
            for found in ast.walk(ast.Module(node.body, []))
            for name in ([a.name for a in found.names] if isinstance(found, ast.Import)
                         else [found.module or ""] if isinstance(found, ast.ImportFrom) else [])}


def _needs(tree: SourceTree, worker: Path) -> dict[str, str]:
    """Each package that ``worker``'s modules, and all they import, cannot do without, and one
    module that imports it."""
    needs: dict[str, str] = {}
    seen: set[Module] = set()
    todo = [m for m in tree.modules if m.path.is_relative_to(worker)]
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        todo += filter(None, map(tree.module, tree.reached(module, MODULE, DEFERRED)))
        ours = {root_name(), *_can_do_without(module)}
        needs.update({imp.top: module.rel.as_posix() for imp in module.imports
                      if imp.where in (MODULE, DEFERRED) and imp.top not in ours
                      and not stdlib(imp.top)})
    return needs


def not_in_the_lock(tree: SourceTree) -> list[str]:
    bad = []
    for lock in sorted(tree.root.glob("engines/*/backends/*/locks/*.txt")):
        pinned = re.findall(r"^([\w.-]+)(?:==| @ )", lock.read_text(encoding="utf-8"), re.MULTILINE)
        words = {word for name in pinned for word in re.split(r"[-_.]", name.lower())}
        bad += [f"{lock.relative_to(tree.root).as_posix()}: lacks {package}, which {user} imports"
                for package, user in _needs(tree, lock.parents[1] / "worker").items()
                if SOLD_AS.get(package, package).lower().split("_")[0] not in words]
    return bad


CHECKS = {"W1": worker_reach, "W2": reaching_into_workers, "W3": inits_on_the_way,
          "W6": parts_of_one_engine, "W7": not_in_the_lock}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_the_worker_rule(rule):
    assert CHECKS[rule](TREE) == []


@pytest.mark.parametrize("dotted", SHARED[1:])
def test_what_a_worker_shares_with_the_gateway_is_stdlib_only(dotted):
    assert [imp.top for imp in TREE.module(dotted).imports if not stdlib(imp.top)] == []


def test_the_copy_holds_the_worker_side_and_what_it_may_import(tmp_path):
    """No more, no less: a gateway file that is copied is a file nobody may change freely."""
    target = WorkerPackage("test", SOURCE).ensure(tmp_path) / "omnia_infer"
    copied = {p.relative_to(target).as_posix() for p in target.rglob("*.py")}
    allowed = {m.rel.as_posix() for m in TREE.modules if m.on_the_worker_side
               or m.parts[0] == "client" or m.dotted in SHARED}
    beside = {path for path in copied - allowed
              if not path.endswith("__init__.py") and not re.fullmatch(
                  r"engines/\w+(/backends/\w+)?/options\.py", path)}
    assert allowed <= copied and beside == set()


# --- W4 ----------------------------------------------------------------------------------------
def _with_a_worker() -> dict:
    from omnia_infer.engines.registry import ENGINES

    return {name: engine for name, engine in ENGINES.items() if getattr(engine, "worker", "")}


def _worker_of(engine: type) -> type:
    module, _, name = engine().worker_path().partition(":")
    return getattr(importlib.import_module(module), name)


def _fields(options: type) -> dict:
    return {field.name: (field.type, field.default) for field in dataclasses.fields(options)}


@pytest.mark.parametrize("name", sorted(_with_a_worker()))
def test_an_engine_s_worker_is_a_class_with_nothing_left_abstract(name):
    """The class ``engine.worker`` names, in its own ``worker/`` folder."""
    found = _worker_of(_with_a_worker()[name])
    assert not found.__abstractmethods__, f"{found} lacks {found.__abstractmethods__}"


#: What a launch may be made for, and paths of this machine that must not leave it unseen.
_DEVICES = (Device("cpu", 0, "CPU", 0), Device("nvidia", 0, "a card", 24576),
            Device("apple", 0, "Apple", 16384))
_ENV = EngineEnv(Path("/here/env"), Path("/here/models"), library_dirs=("/here/cuda",))


def _launches(name: str, engine: type):
    """``(model, device, launch)`` of every catalog model of this engine, on every device."""
    for spec in ModelCatalog().models():
        for variant in (v for v in spec.variants if v.engine == name):
            weights = _ENV.model_cache / spec.kind.value / spec.id
            options = {**engine().catalog_options(variant, Mode.CPU, weights), **variant.options}
            for device in _DEVICES:
                mode = "cpu" if device.backend == "cpu" else "gpu"
                model = ServedModel(id=spec.id, kind=spec.kind.value, mode=mode, options=options,
                                    additional_config=variant.additional_config)
                yield model, device, engine().launch(model, device, _ENV, 9000)


def misinformed(engine: type, settings: type, launches) -> list[str]:
    """What is wrong with what a worker is started with. Its ``Settings`` is its engine's
    ``Options``, or extends them by what ``worker_settings`` adds: that is no option, so nobody
    can configure it. ``model``, a folder of the gateway's machine, is not told: ``--model-dir``
    says it, which another machine can translate."""
    options, whole = _fields(engine.Options), _fields(settings)
    if options and not issubclass(settings, engine.Options):
        return [f"{settings.__name__} does not extend {engine.Options.__name__}"]
    bad = []
    for model, device, launch in launches:
        given = engine().worker_settings(model, device)
        said = dict(zip(launch.argv[4::2], launch.argv[5::2], strict=True))
        told = json.loads(said.get("--settings", "{}"))
        bad += [f"nobody fills in {name}" for name in whole.keys() - options.keys() - given.keys()]
        bad += [f"{name} is told and not in the settings" for name in told.keys() - whole.keys()]
        if "/here" in json.dumps(told):
            bad.append(f"a path of this machine is told: {told}")
        if not Path(said["--model-dir"]).is_relative_to(_ENV.model_cache):
            bad.append(f"--model-dir {said['--model-dir']}")
        if not bad:
            configured = engine().check_options(model)
            arrived = read_settings(type("Worker", (EngineWorker,), {"Settings": settings}), told,
                                    Path())
            bad += [f"{name} is lost" for name in options.keys() - told.keys() - {"model"}
                    if getattr(arrived, name) != getattr(configured, name)]
    return sorted(set(bad))


@pytest.mark.parametrize("name", sorted(_with_a_worker()))
def test_a_worker_is_told_the_options_and_what_only_the_gateway_knows(name):
    engine = _with_a_worker()[name]
    assert misinformed(engine, _worker_of(engine).Settings, _launches(name, engine)) == []


@dataclasses.dataclass(frozen=True)
class _SayOptions:
    model: str = "/here/models/say"
    voice: str = "own"


@dataclasses.dataclass(frozen=True)
class _SaySettings(_SayOptions):
    device: str = "cpu"


class _Say(WorkerEngine):
    kind, worker, Options = Kind.TTS, "Say", _SayOptions

    def worker_settings(self, model, device):
        return {**super().worker_settings(model, device), "device": device.backend}


class _SayTheFolder(_Say):
    def worker_settings(self, model, device):
        return {**super().worker_settings(model, device), "device": self.check_options(model).model}


class _SayNothing(_Say):
    worker_settings = WorkerEngine.worker_settings


@pytest.mark.parametrize("engine, settings, why", [
    (_Say, _SaySettings, []),
    (_Say, EngineWorker.Settings, ["NoSettings does not extend _SayOptions"]),
    (_Say, _SayOptions, ["device is told and not in the settings"]),
    (_SayNothing, _SaySettings, ["nobody fills in device"]),
    (_SayTheFolder, _SaySettings, ["a path of this machine is told: {'device': '/here/x', "
                                   "'voice': 'low'}"])])
def test_a_worker_told_too_little_or_too_much_is_reported(engine, settings, why):
    model = ServedModel(id="say", kind="tts", mode="cpu", options={"model": "/here/x",
                                                                    "voice": "low"})
    launch = engine().launch(model, _DEVICES[0], _ENV, 9000)
    assert misinformed(engine, settings, [(model, _DEVICES[0], launch)]) == why


# --- W5 ----------------------------------------------------------------------------------------
def test_every_copied_file_imports_without_a_single_package(tmp_path):
    copy = WorkerPackage("test", SOURCE).ensure(tmp_path)
    names = sorted(
        ".".join(p.relative_to(copy).with_suffix("").parts).removesuffix(".__init__")
        for p in (copy / "omnia_infer").rglob("*.py") if p.name != "__main__.py")
    script = (f"import importlib, sys\nsys.path.insert(0, {str(copy)!r})\n"
              f"for name in {names!r}:\n    try:\n        importlib.import_module(name)\n"
              "    except BaseException as exc:\n"
              "        print(f'{name}: {type(exc).__name__}: {exc}')\n")
    done = subprocess.run([sys.executable, "-I", "-S", "-c", script], capture_output=True,
                          text=True, timeout=120)
    assert done.stdout.splitlines() == [] and done.returncode == 0, done.stderr


# --- each check fails on a planted violation ---------------------------------------------------
_VIOLATIONS = {
    "W1": {"__init__.py": "", "engines/__init__.py": "", "engines/tts/__init__.py": "",
           "engines/tts/backends/__init__.py": "",
           "engines/tts/backends/say/__init__.py": "",
           "engines/tts/backends/say/worker/__init__.py": "",
           "engines/tts/backends/say/worker/a.py": "from omnia_infer.core.home import HomeLayout\n",
           "engines/tts/backends/say/worker/b.py": "def f():\n    import httpx\n",
           "engines/tts/backends/say/worker/c.py":
               "from omnia_infer.core.multipart_form import MultipartForm\n"
               "from omnia_infer.engines.tts.backends.say.options import SayOptions\n"
               "from omnia_infer.engines.tts.backends.piper.options import PiperOptions\n"},
    "W2": {"__init__.py": "", "engines/__init__.py": "", "engines/worker/__init__.py": "",
           "gateway/__init__.py": "",
           "gateway/y.py": "def f():\n    from omnia_infer.engines.worker import server\n"},
    "W3": {"__init__.py": "import os\n", "core/__init__.py": "", "engines/__init__.py": "",
           "engines/tts/__init__.py": "from omnia_infer.engines.tts.base import X\n",
           "engines/tts/backends/__init__.py": "",
           "engines/tts/backends/say/__init__.py": "",
           "engines/tts/backends/say/worker/__init__.py":
               "from omnia_infer.engines.tts.backends.say.worker.synthesizer import Say\n"},
    "W6": {f"engines/{path}": text for path, text in {
        "worker/assets/two.py": "", "worker/assets/one.py": "", "worker/assets/nobody.py": "",
        "tts/backends/say/worker/voice.py":
            "def f():\n    from omnia_infer.engines.worker.assets import one, two\n",
        "stt/backends/hum/worker/ear.py":
            "from omnia_infer.engines.worker.assets.two import T\n"}.items()},
    "W7": {f"engines/{path}": text for path, text in {
        "worker/sound.py": "def read():\n    import av\n    import numpy\n",
        "stt/backends/hum/locks/linux-x86_64-cpu.txt": "hum-ai==1.0 \\\n    --hash=x\nnumpy==2.0\n",
        "stt/backends/hum/worker/ear.py":
            "import hum\nfrom omnia_infer.engines.worker.sound import read\n"
            "try:\n    import setproctitle\nexcept ImportError:\n    setproctitle = None\n",
    }.items()},
}
_EXPECTED_HITS = {"W1": 3, "W2": 1, "W3": 2, "W6": 2, "W7": 1}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_worker_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)
