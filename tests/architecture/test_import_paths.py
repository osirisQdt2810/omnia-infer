"""The import paths other things depend on: the installed commands, ``python -m``, the module
paths the engines start their workers by, and every package's public names."""

from __future__ import annotations

import importlib
import pkgutil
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
    """``omnia-infer`` and 0.3's ``omnia-llm``: what a deployed unit file or alias runs."""
    module, _, attribute = target.partition(":")
    assert (name, target) in {("omnia-infer", "omnia_infer.cli:main"),
                              ("omnia-llm", "omnia_infer.cli:main")}
    assert callable(getattr(importlib.import_module(module), attribute))


@pytest.mark.parametrize("module", ["omnia_infer", "omnia_llm", "omnia_infer.cli"])
def test_python_m_runs_the_command(module):
    done = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0 and "usage: omnia-infer" in done.stdout


@pytest.mark.parametrize("module", ["omnia_infer.workers.stt.whisper_main",
                                    "omnia_infer.workers.tts.tts_main",
                                    "omnia_infer.workers.embeddings.embeddings_main",
                                    "omnia_infer.workers.image.image_main"])
def test_the_worker_modules_the_engines_start_have_a_main(module):
    """An engine's command names its worker by module path: a moved worker is a model that
    never starts."""
    assert callable(importlib.import_module(module).main)


def test_the_engines_still_name_those_workers():
    from omnia_infer.engines.image import diffusers
    from omnia_infer.engines.stt import faster_whisper
    from omnia_infer.engines.tts import kokoro, piper, viet_tts

    sources = [Path(m.__file__).read_text(encoding="utf-8")
               for m in (diffusers, faster_whisper, kokoro, piper, viet_tts)]
    for module in ("omnia_infer.workers.stt.whisper_main", "omnia_infer.workers.tts.tts_main",
                   "omnia_infer.workers.image.image_main"):
        assert any(f'"{module}"' in source for source in sources), module


def test_the_presets_init_reads_are_packaged():
    assert PYPROJECT["tool"]["setuptools"]["package-data"]["omnia_infer"] == [
        "presets/*.toml", "engines/locks/*/*.txt"]
    presets = Path(omnia_infer.__file__).parent / "presets"
    assert {p.name for p in presets.glob("*.toml")} == {"cpu.toml", "gpu.toml"}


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
        "    for loaded in [m for m in sys.modules if m.split('.')[0] in "
        "('omnia_infer', 'omnia_llm')]:\n"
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
