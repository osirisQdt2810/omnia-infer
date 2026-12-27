"""Worker rules (W1-W4): ``workers/`` runs inside an engine's own venv, which holds a copy of
exactly ``omnia_infer/__init__.py``, ``core/__init__.py``, ``core/multipart_form.py``,
``workers/`` and ``client/`` (``WorkerPackage``) — so a worker that reached any further would fail
there, and the gateway never reaches into a worker either.

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must
report.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

from tests.architecture.source_tree import SOURCE, SourceTree, stdlib, synthetic_tree

TREE = SourceTree()
#: W1: what a worker may import from ``omnia_infer``.
WORKER_MAY_IMPORT = ("omnia_infer.engines.worker", "omnia_infer.core.multipart_form",
                     "omnia_infer.client")
#: W1: what a worker never imports, wherever the statement sits.
GATEWAY_ONLY = frozenset({"fastapi", "uvicorn", "httpx"})
#: W2: reaches into ``workers/`` from outside it: none since 1.1 (the catalog reads its own
#: generated ``entries/weights.py``, D39).
OUTSIDE_ALLOWED: set[tuple[str, str]] = set()
#: W3: files with no import statement at all, and the module that imports only the stdlib.
IMPORT_FREE = ("__init__.py", "core/__init__.py")
STDLIB_ONLY = "core/multipart_form.py"


def _is_worker(module) -> bool:
    return module.parts[0] == "workers"


# --- W1 ----------------------------------------------------------------------------------------
def worker_reach(tree: SourceTree) -> list[str]:
    bad = []
    for module in filter(_is_worker, tree.modules):
        for target in tree.reached(module):
            if not any(target == ok or target.startswith(ok + ".") for ok in WORKER_MAY_IMPORT):
                bad.append(f"{module.rel}: a worker imports {target}")
        bad += [f"{module.rel}: a worker imports {imp.top}" for imp in module.imports
                if imp.top in GATEWAY_ONLY]
    return bad


# --- W2 ----------------------------------------------------------------------------------------
def reaching_into_workers(tree: SourceTree) -> list[str]:
    return [f"{m.rel}: imports {t}" for m in tree.modules if not _is_worker(m)
            for t in tree.reached(m) if t.startswith("omnia_infer.engines.worker")
            and (m.rel.as_posix(), t) not in OUTSIDE_ALLOWED]


# --- W3 ----------------------------------------------------------------------------------------
def copied_files_importing(tree: SourceTree) -> list[str]:
    bad = [f"{m.rel}: is copied into engine envs and imports something"
           for m in tree.modules if m.rel.as_posix() in IMPORT_FREE and m.imports]
    bad += [f"{m.rel}: imports {imp.top}, not the stdlib" for m in tree.modules
            if m.rel.as_posix() == STDLIB_ONLY for imp in m.imports if not stdlib(imp.top)]
    return bad


CHECKS = {"W1": worker_reach, "W2": reaching_into_workers, "W3": copied_files_importing}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_the_worker_rule(rule):
    assert CHECKS[rule](TREE) == []


def test_the_worker_package_copies_exactly_what_workers_may_import(tmp_path):
    """W3: ``WorkerPackage``'s copy list is ``__init__.py``, ``core/__init__.py``,
    ``core/multipart_form.py``, ``workers/`` and ``client/`` — no more, no less."""
    from omnia_infer.library.install.env.worker_package import WorkerPackage

    target = WorkerPackage("test", SOURCE).ensure(tmp_path)
    copied = {p.relative_to(target).as_posix()
              for p in target.rglob("*.py") if "__pycache__" not in p.parts}
    expected = {"omnia_infer/__init__.py", "omnia_infer/core/__init__.py",
                "omnia_infer/core/multipart_form.py"} | {
        f"omnia_infer/{p.relative_to(SOURCE).as_posix()}"
        for package in ("workers", "client") for p in (SOURCE / package).rglob("*.py")
        if "__pycache__" not in p.parts}
    assert copied == expected


# --- W4 ----------------------------------------------------------------------------------------
_WORKER_TARGETS = sorted({target for path in (SOURCE / "inference" / "engines").rglob("*.py")
                          for target in re.findall(r'"-m", "(omnia_infer\.workers[\w.]*)"',
                                                   path.read_text(encoding="utf-8"))})


def test_the_engines_name_every_worker_kind():
    assert _WORKER_TARGETS == ["omnia_infer.engines.embeddings.worker", "omnia_infer.engines.image.worker",
                               "omnia_infer.engines.ocr.worker", "omnia_infer.engines.stt.worker",
                               "omnia_infer.engines.tts.worker", "omnia_infer.engines.vad.worker"]


@pytest.mark.parametrize("target", _WORKER_TARGETS)
def test_each_worker_an_engine_names_runs_as_a_package(target):
    """W4: an engine starts its worker by package path: the target is a package with a
    ``__main__.py``, and its ``app.main`` is callable — a moved worker is a model that never
    starts."""
    package = importlib.import_module(target)
    assert Path(package.__file__).name == "__init__.py", f"{target} is not a package"
    assert (Path(package.__file__).parent / "__main__.py").is_file(), f"{target} has no __main__"
    assert callable(importlib.import_module(f"{target}.app").main)


# --- each check fails on a planted violation ---------------------------------------------------
_VIOLATIONS = {
    "W1": {"__init__.py": "", "workers/__init__.py": "",
           "workers/a.py": "from omnia_infer.core.home import HomeLayout\n",
           "workers/b.py": "def f():\n    import httpx\n",
           "workers/c.py": "from omnia_infer.core.multipart_form import MultipartForm\n"},
    "W2": {"__init__.py": "", "server/__init__.py": "", "server/x.py": "",
           "server/y.py": "def f():\n    from omnia_infer.engines.tts.worker import pins\n"},
    "W3": {"__init__.py": "import os\n", "core/__init__.py": "",
           "core/multipart_form.py": "import email\nimport httpx\n"},
}
_EXPECTED_HITS = {"W1": 2, "W2": 1, "W3": 2}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_worker_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)


def test_every_speech_engine_has_a_recogniser_of_its_name():
    """D45: ``--engine <name>`` starts the recogniser registered under the engine's own name, so
    a speech engine without one is a model that never starts, and a recogniser without an engine
    is dead code."""
    from omnia_infer.engines.registry import ENGINES

    from omnia_infer.client.schemas.values import Kind
    from omnia_infer.engines.stt.worker.recogniser import RECOGNISERS

    speech = {name for name, engine in ENGINES.items() if engine.kind == Kind.STT}
    assert speech == set(RECOGNISERS)
