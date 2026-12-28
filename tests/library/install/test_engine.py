"""``EngineInstaller``: a pinned archive is fetched at its exact byte size, one progress bar
covers the whole plan (weighted by each step's size, never back), and a cancel stops the plan
before its next step. An engine that needs something of the system is tried once it is there; one
that was a part of another takes that one's environment over."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.builds.requirements import (
    BinaryRequirement,
    GpuLibsRequirement,
    InstallPlan,
    PythonRequirement,
)
from omnia_infer.engines.registry import ENGINES
from omnia_infer.library.install import engine as engine_module
from omnia_infer.library.install.engine import CannotImport, EngineInstaller
from omnia_infer.library.install.env.builder import EnvBuildCancelled, LockSelector
from omnia_infer.library.install.state.engines import InstallRecord

_ENV = Environment(Platform("linux", "x86_64", "cuda"), MemoryModel("discrete", 24576))


class RecordingFetch:
    """Reports each asset in four chunks and records what it was asked for."""

    def __init__(self):
        self.assets = []

    def fetch(self, asset, dest, progress, cancelled=lambda: False):
        self.assets.append(asset)
        for quarter in range(5):
            progress(asset.size * quarter // 4, asset.size)
        return dest


class InstantProvisioner:
    """A Python already present: it reports itself done at once."""

    def provision(self, requirement, env, runtime_dir, *, progress):
        progress(100, 100)
        return Path(sys.executable)


def _installer(tmp_path, fetch) -> EngineInstaller:
    return EngineInstaller(tmp_path / "home", tmp_path / "models", "0.7.0", tmp_path / "src",
                           fetch=fetch, provisioner=InstantProvisioner())


@pytest.fixture(autouse=True)
def _no_unpacking(monkeypatch):
    monkeypatch.setattr(engine_module.LlamaCppBuilds, "install",
                        staticmethod(lambda binary_path, archive, dest: dest / binary_path))
    monkeypatch.setattr(engine_module.CudaLibsPins, "install",
                        staticmethod(lambda version, archive, root: root / version))


def test_a_binary_is_fetched_at_its_exact_pinned_size(tmp_path):
    fetch = RecordingFetch()
    plan = InstallPlan((BinaryRequirement("https://x/llama.tar.gz", "0" * 64, 17_066_377,
                                          "llama/llama-server"),
                        GpuLibsRequirement("12.8", "https://x/cublas.whl", "1" * 64,
                                           594_346_921)))
    _installer(tmp_path, fetch).install("llamacpp", plan, _ENV)
    assert [a.size for a in fetch.assets] == [17_066_377, 594_346_921]


def test_one_bar_covers_the_whole_plan_and_never_goes_back(tmp_path):
    seen = []
    plan = InstallPlan((PythonRequirement((3, 10)),
                        BinaryRequirement("https://x/a.tar.gz", "0" * 64, 30_000_000, "a/x"),
                        GpuLibsRequirement("12.8", "https://x/w.whl", "1" * 64, 70_000_000)))
    _installer(tmp_path, RecordingFetch()).install(
        "llamacpp", plan, _ENV, progress=lambda done, total: seen.append(done / total))

    assert seen == sorted(seen), "the bar went back"
    assert seen[-1] == 1.0
    # The Python already present is a sliver, not the whole bar; the archive is ~30%.
    assert seen[0] < 0.05
    assert 0.25 < max(f for f in seen if f < 0.35) <= 0.31
    assert len({round(f, 2) for f in seen}) > 6, "progress jumped instead of moving"


def test_a_cancel_stops_before_the_next_step(tmp_path):
    fetch = RecordingFetch()
    plan = InstallPlan((PythonRequirement((3, 10)),
                        BinaryRequirement("https://x/a.tar.gz", "0" * 64, 1000, "a/x")))
    with pytest.raises(EnvBuildCancelled):
        _installer(tmp_path, fetch).install("llamacpp", plan, _ENV, cancelled=lambda: True)
    assert fetch.assets == []


# --- one that needs something of the system ------------------------------------------------------
_MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
#: 1.6 to 1.7.2's plan for page reading on a Mac, whose environment held both engines.
_OLD_LOCK = ENGINES.get("apple_vision").was_part_of["rapidocr"][0]


@pytest.fixture
def imports(monkeypatch):
    """What the engine's own Python answers when it is asked to import; the questions."""
    answer = types.SimpleNamespace(returncode=0, stderr="", asked=[])

    def run(argv, **_kwargs):
        answer.asked.append((argv[0], argv[-1]))
        return answer

    monkeypatch.setattr(engine_module.subprocess, "run", run)
    return answer


def _built(tmp_path, monkeypatch) -> EngineInstaller:
    installer = _installer(tmp_path, RecordingFetch())
    monkeypatch.setattr(installer, "_build_pip_env", lambda step, env_root, *_: env_root.mkdir(
        parents=True))
    return installer


def _vision_plan() -> InstallPlan:
    return ENGINES.get("apple_vision")().requirements(Mode.CPU, _MAC)


def test_it_is_tried_in_its_environment_once_that_is_built(tmp_path, monkeypatch, imports):
    env = _built(tmp_path, monkeypatch).install("apple_vision", _vision_plan(), _MAC)
    assert env.root == tmp_path / "home" / "engines" / "apple_vision" / "env"
    assert imports.asked == [(str(env.python), "import Vision, Quartz")]


def test_one_that_cannot_run_here_leaves_nothing_behind(tmp_path, monkeypatch, imports):
    imports.returncode, imports.stderr = 1, "Traceback\n  ...\nImportError: no Vision\n"
    with pytest.raises(CannotImport, match="^ImportError: no Vision$"):
        _built(tmp_path, monkeypatch).install("apple_vision", _vision_plan(), _MAC)
    assert not (tmp_path / "home" / "engines" / "apple_vision").exists()


def test_an_engine_that_asks_nothing_of_the_system_is_not_tried(tmp_path, monkeypatch, imports):
    plan = ENGINES.get("piper")().requirements(Mode.CPU, _MAC)
    _built(tmp_path, monkeypatch).install("piper", plan, _MAC)
    assert imports.asked == []


# --- one that was a part of another ---------------------------------------------------------------
def _prepared_before(tmp_path, lock: str = _OLD_LOCK) -> InstallRecord:
    """A home where an older version prepared page reading."""
    env = tmp_path / "home" / "engines" / "rapidocr" / "env"
    env.mkdir(parents=True)
    (env / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    record = InstallRecord(tmp_path / "home" / "state" / "installed.json")
    record.mark_installed("rapidocr", "cpu", lock, "1.7.2")
    return record


def test_the_environment_becomes_its_own_and_nothing_is_prepared_again(tmp_path, imports):
    record, engines = _prepared_before(tmp_path), tmp_path / "home" / "engines"
    _installer(tmp_path, None).take_over(record, _MAC)

    assert [p.name for p in engines.iterdir()] == ["apple_vision"]
    assert (engines / "apple_vision" / "env" / "pyvenv.cfg").is_file()
    assert list(record.read()) == ["apple_vision"]
    assert record.is_installed("apple_vision", "cpu", LockSelector().fingerprint(_vision_plan()))
    assert [said for _python, said in imports.asked] == ["import Vision, Quartz"]
    _installer(tmp_path, None).take_over(record, _MAC)  # the next start asks nothing more
    assert len(imports.asked) == 1


def test_a_start_that_was_cut_off_between_the_two_is_finished_by_the_next(tmp_path, imports):
    record, engines = _prepared_before(tmp_path), tmp_path / "home" / "engines"
    (engines / "rapidocr").rename(engines / "apple_vision")
    _installer(tmp_path, None).take_over(record, _MAC)
    assert list(record.read()) == ["apple_vision"]


def test_where_it_cannot_run_the_other_goes_on_and_nobody_asks_again(tmp_path, imports):
    imports.returncode, imports.stderr = 1, "ImportError: no Vision"
    record = _prepared_before(tmp_path)
    for _start in range(2):
        _installer(tmp_path, None).take_over(record, _MAC)
    assert record.unable("apple_vision") == "ImportError: no Vision" and len(imports.asked) == 1
    assert record.is_installed("rapidocr", "cpu", _OLD_LOCK)
    assert (tmp_path / "home" / "engines" / "rapidocr" / "env").is_dir()


@pytest.mark.parametrize("env, lock, reader", [
    (_ENV, _OLD_LOCK, "auto"), (_MAC, "another lock", "auto"), (_MAC, _OLD_LOCK, "model")])
def test_nothing_is_taken_where_it_does_not_run_or_was_not_in_there(tmp_path, monkeypatch, imports,
                                                                    env, lock, reader):
    monkeypatch.setenv("OMNIA_INFER_OCR_READER", reader)
    record = _prepared_before(tmp_path, lock)
    _installer(tmp_path, None).take_over(record, env)
    assert list(record.read()) == ["rapidocr"] and imports.asked == []
