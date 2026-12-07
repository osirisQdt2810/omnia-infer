"""The import paths other things depend on: the installed commands, ``python -m``, the module
paths the engines start their workers by, and every package's public names."""

from __future__ import annotations

import importlib
import pkgutil
import re
import subprocess
import sys
from pathlib import Path

import pytest

import omnia_infer

try:  # stdlib from 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
#: Every module of the package, by dotted name.
MODULES = sorted(m.name for m in pkgutil.walk_packages(omnia_infer.__path__, "omnia_infer.")
                 if not m.name.endswith("__main__"))


@pytest.mark.parametrize("name, target", sorted(PYPROJECT["project"]["scripts"].items()))
def test_each_installed_command_names_a_callable(name, target):
    """``omnia-infer``: what a deployed unit file or alias runs."""
    module, _, attribute = target.partition(":")
    assert (name, target) == ("omnia-infer", "omnia_infer.cli:main")
    assert callable(getattr(importlib.import_module(module), attribute))


def test_python_m_runs_the_command():
    done = subprocess.run([sys.executable, "-m", "omnia_infer", "--help"], capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0 and "usage: omnia-infer" in done.stdout


#: Every ``-m omnia_infer.workers.<kind>`` an engine's launch names, read from the engines' own
#: source (W4): a moved worker is a model that never starts.
_ENGINES_DIR = Path(omnia_infer.__file__).parent / "inference" / "engines"
_ENGINE_SOURCES = sorted(_ENGINES_DIR.rglob("*.py"))
_WORKER_TARGETS = sorted({target for path in _ENGINE_SOURCES
                          for target in re.findall(r'"-m", "(omnia_infer\.workers[\w.]*)"',
                                                   path.read_text(encoding="utf-8"))})


def test_the_engines_name_every_worker_kind():
    assert _WORKER_TARGETS == ["omnia_infer.workers.embeddings", "omnia_infer.workers.image",
                               "omnia_infer.workers.stt", "omnia_infer.workers.tts"]


@pytest.mark.parametrize("target", _WORKER_TARGETS)
def test_each_worker_an_engine_names_runs_as_a_package(target):
    """W4: the target is a package with a ``__main__.py``, and its ``app.main`` is callable."""
    package = importlib.import_module(target)
    assert Path(package.__file__).name == "__init__.py", f"{target} is not a package"
    assert (Path(package.__file__).parent / "__main__.py").is_file(), f"{target} has no __main__"
    assert callable(importlib.import_module(f"{target}.app").main)


def test_the_engine_locks_are_packaged():
    assert PYPROJECT["tool"]["setuptools"]["package-data"]["omnia_infer"] == [
        "inference/engines/locks/*/*.txt"]


@pytest.mark.parametrize("module", MODULES)
def test_every_public_name_a_package_exports_is_there(module):
    imported = importlib.import_module(module)
    missing = [name for name in getattr(imported, "__all__", ())
               if not hasattr(imported, name)]
    assert not missing, f"{module}.__all__ names what it does not have: {missing}"


def test_every_module_imports_first_without_a_cycle():
    """Each module imported FIRST, in a fresh copy of the package: a cycle between two modules
    only shows when one of them is the first imported, which the test run's order hides."""
    script = (
        "import importlib, sys, traceback\n"
        "failed = []\n"
        f"for name in {MODULES!r}:\n"
        "    for loaded in [m for m in sys.modules if m.split('.')[0] == 'omnia_infer']:\n"
        "        del sys.modules[loaded]\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except Exception:\n"
        "        failed.append(name + ': ' + traceback.format_exc().splitlines()[-1])\n"
        "print('\\n'.join(failed))\n"
        "sys.exit(1 if failed else 0)\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
