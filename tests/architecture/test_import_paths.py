"""The import paths other things depend on: the installed command, ``python -m``, the packaged
locks, and every package's public names (the worker paths the engines start are
``test_workers.py``'s W4)."""

from __future__ import annotations

import ast
import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import omnia_infer
from tests.architecture.source_tree import Module, SourceTree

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


def test_the_engine_locks_and_the_sound_alike_table_are_packaged():
    assert PYPROJECT["tool"]["setuptools"]["package-data"]["omnia_infer"] == [
    "engines/*/backends/*/locks/*.txt", "gateway/api/openai/audio/sound_alikes/data/*.tsv.gz",
    "gateway/api/openai/audio/sound_alikes/data/NOTICE.md"]


@pytest.mark.parametrize("module", MODULES)
def test_every_public_name_a_package_exports_is_there(module):
    imported = importlib.import_module(module)
    missing = [name for name in getattr(imported, "__all__", ())
               if not hasattr(imported, name)]
    assert not missing, f"{module}.__all__ names what it does not have: {missing}"


def _names_not_there(module: Module) -> list[str]:
    """What ``module`` imports from a module of ours that has no such name."""
    bad = []
    for node in ast.walk(module.tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("omnia_infer"):
            held = importlib.import_module(node.module)
            bad += [f"{module.rel.as_posix()}:{node.lineno}: {node.module} has no {alias.name}"
                    for alias in node.names if not hasattr(held, alias.name)
                    and f"{node.module}.{alias.name}" not in MODULES]
    return bad


def test_every_name_an_import_takes_is_there():
    """Wherever the statement sits: one inside a function fails only when that function runs."""
    assert [bad for module in SourceTree().modules for bad in _names_not_there(module)] == []


def test_a_name_that_is_not_there_is_reported(tmp_path):
    (tmp_path / "x.py").write_text(
        "def f():\n    from omnia_infer.core import registry\n"
        "    from omnia_infer.core.registry import (\n        Registry,\n        Gone)\n")
    assert _names_not_there(Module(tmp_path, tmp_path / "x.py")) == [
        "x.py:3: omnia_infer.core.registry has no Gone"]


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
