"""Worker rules (W1-W5): an engine's folder has two halves, and one of them runs in the engine's own
environment, which holds none of the gateway's packages.

    W1  the worker side (every ``worker/`` folder under ``engines/``) imports only itself,
        ``client/``, ``core/multipart_form.py`` and its own engine's ``options.py``; never the
        gateway's libraries
    W2  nothing else imports a ``worker/`` folder
    W3  every ``__init__.py`` on the way to a ``worker/`` folder imports nothing: it is copied too
    W4  what an engine starts is there, and runs
    W5  every copied file imports in an interpreter that has no packages at all

What is copied is one rule, ``WorkerPackage.files``: these tests read it, they do not repeat it.
W1 to W3 are functions over a :class:`~tests.architecture.source_tree.SourceTree`; each is run once
on the real tree and once on a synthetic tree with a planted violation, which it must report.
"""

from __future__ import annotations

import dataclasses
import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

from omnia_infer.library.install.env.worker_package import WorkerPackage
from tests.architecture.source_tree import SOURCE, SourceTree, stdlib, synthetic_tree

TREE = SourceTree()
#: W1: what a worker may import from ``omnia_infer`` besides worker code.
SHARED = ("omnia_infer.client", "omnia_infer.core.multipart_form")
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


CHECKS = {"W1": worker_reach, "W2": reaching_into_workers, "W3": inits_on_the_way}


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


def _defaults(options: type) -> dict:
    return {field.name: field.default for field in dataclasses.fields(options)}


def test_every_engine_with_a_worker_names_a_class_with_nothing_left_abstract():
    """The class ``engine.worker`` names is in its own ``worker/`` folder and is complete; both
    halves know the same options."""
    from omnia_infer.engines.registry import ENGINES

    for name, engine in ENGINES.items():
        if not getattr(engine, "worker", ""):
            continue
        module, _, cls = engine().worker_path().partition(":")
        found = getattr(importlib.import_module(module), cls)
        assert not found.__abstractmethods__, f"{name}: {found} lacks {found.__abstractmethods__}"
        assert _defaults(found.Options) == _defaults(engine.Options), name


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
}
_EXPECTED_HITS = {"W1": 3, "W2": 1, "W3": 2}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_worker_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)
