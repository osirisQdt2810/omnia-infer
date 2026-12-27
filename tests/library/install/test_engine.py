"""``EngineInstaller``: a pinned archive is fetched at its exact byte size, one progress bar
covers the whole plan (weighted by each step's size, never back), and a cancel stops the plan
before its next step."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.builds.requirements import (
    BinaryRequirement,
    GpuLibsRequirement,
    InstallPlan,
    PythonRequirement,
)
from omnia_infer.library.install import engine as engine_module
from omnia_infer.library.install.engine import EngineInstaller
from omnia_infer.library.install.env.builder import EnvBuildCancelled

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
