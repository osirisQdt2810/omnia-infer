"""Worker rules (W1-W6): an engine's folder has two halves, and one of them runs in the engine's own
environment, which holds none of the gateway's packages.

    W1  the worker side (every ``worker/`` folder under ``engines/``) imports only itself,
        ``client/``, ``core/multipart_form.py`` and its own engine's ``options.py``; never the
        gateway's libraries
    W2  nothing else imports a ``worker/`` folder
    W3  every ``__init__.py`` on the way to a ``worker/`` folder imports nothing: it is copied too
    W4  what an engine starts is there, and runs
    W5  every copied file imports in an interpreter that has no packages at all
    W6  ``engines/worker/`` holds what every engine of ours runs on; what only some use is in its
        ``assets/``, names them in its first line, and has more than one

What is copied is one rule, ``WorkerPackage.files``: these tests read it, they do not repeat it.
W1 to W3 are functions over a :class:`~tests.architecture.source_tree.SourceTree`; each is run once
on the real tree and once on a synthetic tree with a planted violation, which it must report.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Kind
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices import Device
from omnia_infer.engines.base import WorkerEngine
from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.run import read_setup
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.install.env.worker_package import WorkerPackage
from tests.architecture.source_tree import SOURCE, SourceTree, stdlib, synthetic_tree

TREE = SourceTree()
#: W1: what a worker may import from ``omnia_infer`` besides worker code.
SHARED = ("omnia_infer.client", "omnia_infer.core.multipart_form")
#: W1: what a worker never imports, wherever the statement sits.
GATEWAY_ONLY = frozenset({"fastapi", "httpx", "starlette", "uvicorn"})
#: W6: a part that a kind's own ``worker/`` keeps for one of its engines.
KEPT_FOR = {"omnia_infer.engines.stt.worker.phonemes.": "wav2vec2_onnx"}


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
def assets_and_users(tree: SourceTree) -> list[str]:
    """Each module of ``engines/worker/assets/``: do its first words name the engines whose worker
    reaches it, and are there more than one?"""
    bad = []
    for asset in (m for m in tree.modules if m.parts[:3] == ("engines", "worker", "assets")
                  and not m.is_init):
        reaching = [m for m in tree.modules if asset.dotted in tree.reached(m)]
        users = {m.parts[3] for m in reaching if m.parts[2] == "backends"} | {
            engine for m in reaching for part, engine in KEPT_FOR.items()
            if m.dotted.startswith(part)}
        said = re.match(r"Used by: ([\w, ]+)\.", asset.docstring)
        if not said or set(said[1].split(", ")) != users:
            bad.append(f"{asset.rel}: is used by {', '.join(sorted(users)) or 'no engine'}")
        elif len(users) < 2:
            bad.append(f"{asset.rel}: the folder of its one user is its place")
    return bad


CHECKS = {"W1": worker_reach, "W2": reaching_into_workers, "W3": inits_on_the_way,
          "W6": assets_and_users}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_the_worker_rule(rule):
    assert CHECKS[rule](TREE) == []


def test_the_form_reader_a_worker_shares_is_stdlib_only():
    module = TREE.module("omnia_infer.core.multipart_form")
    assert [imp.top for imp in module.imports if not stdlib(imp.top)] == []


def test_the_copy_holds_the_worker_side_and_what_it_may_import(tmp_path):
    """No more, no less: a gateway file that is copied is a file nobody may change freely."""
    target = WorkerPackage("test", SOURCE).ensure(tmp_path) / "omnia_infer"
    copied = {p.relative_to(target).as_posix() for p in target.rglob("*.py")}
    allowed = {m.rel.as_posix() for m in TREE.modules if m.on_the_worker_side
               or m.parts[0] == "client" or m.dotted == "omnia_infer.core.multipart_form"}
    beside = {path for path in copied - allowed
              if not path.endswith("__init__.py") and not re.fullmatch(
                  r"engines/\w+/backends/\w+/options\.py", path)}
    assert allowed <= copied and beside == set()


# --- W4 ----------------------------------------------------------------------------------------
_STARTED = sorted({target for path in (SOURCE / "engines").rglob("engine.py")
                   for target in re.findall(r'"-m",\s*"(omnia_infer\.engines[\w.]*)"',
                                            path.read_text(encoding="utf-8"))})


@pytest.mark.parametrize("target", _STARTED)
def test_what_an_engine_starts_runs_as_a_package(target):
    package = importlib.import_module(target)
    assert Path(package.__file__).name == "__init__.py", f"{target} is not a package"
    assert (Path(package.__file__).parent / "__main__.py").is_file(), f"{target} has no __main__"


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
            options = {**engine().weights_options(weights, variant), **variant.options}
            for device in _DEVICES:
                mode = "cpu" if device.backend == "cpu" else "gpu"
                model = ServedModel(id=spec.id, kind=spec.kind.value, mode=mode, options=options,
                                    additional_config=variant.additional_config)
                yield model, device, engine().launch(model, device, _ENV, 9000)


def misinformed(engine: type, setup: type, launches) -> list[str]:
    """What is wrong with what a worker is told. Its ``Setup`` is its engine's ``Options``, or
    extends them by what ``worker_facts`` fills in: a fact is no option, so nobody can configure
    it. ``model``, a folder of the gateway's machine, is not told: ``--model-dir`` says it, which
    another machine can translate."""
    options, whole = _fields(engine.Options), _fields(setup)
    if options and not issubclass(setup, engine.Options):
        return [f"{setup.__name__} does not extend {engine.Options.__name__}"]
    bad = []
    for model, device, launch in launches:
        facts = engine().worker_facts(model, device).keys()
        said = dict(zip(launch.argv[4::2], launch.argv[5::2], strict=True))
        told = json.loads(said.get("--setup", "{}"))
        bad += [f"nobody fills in {name}" for name in whole.keys() - options.keys() - facts]
        bad += [f"{name} is told and not in the setup" for name in told.keys() - whole.keys()]
        if "/here" in json.dumps(told):
            bad.append(f"a path of this machine is told: {told}")
        if not Path(said["--model-dir"]).is_relative_to(_ENV.model_cache):
            bad.append(f"--model-dir {said['--model-dir']}")
        if not bad:
            configured = engine().check_options(model)
            arrived = read_setup(type("Worker", (EngineWorker,), {"Setup": setup}), told, Path())
            bad += [f"{name} is lost" for name in options.keys() - facts - {"model"}
                    if getattr(arrived, name) != getattr(configured, name)]
    return sorted(set(bad))


@pytest.mark.parametrize("name", sorted(_with_a_worker()))
def test_a_worker_is_told_the_options_and_what_only_the_gateway_knows(name):
    engine = _with_a_worker()[name]
    assert misinformed(engine, _worker_of(engine).Setup, _launches(name, engine)) == []


@dataclasses.dataclass(frozen=True)
class _SayOptions:
    model: str = "/here/models/say"
    voice: str = "own"


@dataclasses.dataclass(frozen=True)
class _SaySetup(_SayOptions):
    device: str = "cpu"


class _Say(WorkerEngine):
    kind, worker, Options = Kind.TTS, "Say", _SayOptions

    def worker_facts(self, model, device):
        return {"device": device.backend}


class _SayTheFolder(_Say):
    def worker_facts(self, model, device):
        return {"device": self.check_options(model).model}


class _SayNothing(_Say):
    worker_facts = WorkerEngine.worker_facts


@pytest.mark.parametrize("engine, setup, why", [
    (_Say, _SaySetup, []), (_Say, EngineWorker.Setup, ["NoSetup does not extend _SayOptions"]),
    (_Say, _SayOptions, ["device is told and not in the setup"]),
    (_SayNothing, _SaySetup, ["nobody fills in device"]),
    (_SayTheFolder, _SaySetup, ["a path of this machine is told: {'device': '/here/x', "
                                "'voice': 'low'}"])])
def test_a_worker_told_too_little_or_too_much_is_reported(engine, setup, why):
    model = ServedModel(id="say", kind="tts", mode="cpu", options={"model": "/here/x",
                                                                    "voice": "low"})
    launch = engine().launch(model, _DEVICES[0], _ENV, 9000)
    assert misinformed(engine, setup, [(model, _DEVICES[0], launch)]) == why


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
        "worker/assets/two.py": '"""Used by: hum, say.\\n"""\n',
        "worker/assets/one.py": '"""Used by: say."""\n',
        "worker/assets/wrong.py": '"""Used by: hum, shout."""\n',
        "worker/assets/silent.py": '"""A file."""\n',
        "tts/backends/say/worker/a.py":
            "def f():\n    from omnia_infer.engines.worker.assets import one, silent, two\n"
            "    from omnia_infer.engines.worker.assets.two import T\n",
        "tts/backends/hum/worker/b.py":
            "from omnia_infer.engines.worker.assets.two import T\n"
            "from omnia_infer.engines.worker.assets.wrong import W\n"}.items()},
}
_EXPECTED_HITS = {"W1": 3, "W2": 1, "W3": 2, "W6": 3}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_worker_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)
