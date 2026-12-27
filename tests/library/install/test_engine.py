"""``EngineInstaller``: a pinned archive is fetched at its exact byte size, one progress bar
covers the whole plan (weighted by each step's size, never back), a cancel stops the plan
before its next step, and an extension wheel is taken from its platform's release kit (or the
artifacts folder, with the pinned sha256 only) then pip-installed with its hash (D41)."""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

import pytest

from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.builds.requirements import (
    BinaryRequirement,
    BundleMember,
    ExtensionRequirement,
    GpuLibsRequirement,
    InstallPlan,
    PinnedBundle,
    PythonRequirement,
)
from omnia_infer.library.install import engine as engine_module
from omnia_infer.library.install.engine import EngineInstaller
from omnia_infer.library.install.env.builder import EnvBuildCancelled, EnvBuilder
from omnia_infer.library.install.fetch.pinned import FetchError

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

    def download(self, url, dest, progress, cancelled=lambda: False):
        """A release kit holding the test's wheel."""
        self.assets.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as kit:
            kit.writestr(_EXT.member.path, _WHEEL)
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


class RecordingPip:
    """Records each ``pip install`` it is asked for, with the requirements file's text."""

    def __init__(self):
        self.installs = []

    def install(self, python, lock_file, *, cwd=None, progress=None, cancelled=None):
        self.installs.append((python, Path(lock_file).read_text(encoding="utf-8")))


_WHEEL = b"a wheel's bytes"
_KIT = PinnedBundle("1.1.0", "https://x/v1.1.0/omnia-infer-1.1.0-macos-arm64.zip")
_EXT = ExtensionRequirement("omnia-ext-mlx", BundleMember(
    _KIT, "wheels/omnia_ext_mlx-1.1.0-py3-none-any.whl", hashlib.sha256(_WHEEL).hexdigest(),
    len(_WHEEL)))


def _with_pip(tmp_path, fetch, pip, artifacts=None) -> EngineInstaller:
    return EngineInstaller(tmp_path / "home", tmp_path / "models", "0.7.0", tmp_path / "src",
                           fetch=fetch, provisioner=InstantProvisioner(),
                           env_builder=EnvBuilder(pip_runner=pip), artifacts_dir=artifacts)


class TestExtensions:
    def test_a_wheel_is_taken_from_its_kit_then_installed_with_its_hash_into_the_venv(
            self, tmp_path):
        fetch, pip = RecordingFetch(), RecordingPip()

        env = _with_pip(tmp_path, fetch, pip).install("mlx", InstallPlan((_EXT,)), _ENV)

        assert fetch.assets == [_KIT.url]
        ((python, requirements),) = pip.installs
        wheel = tmp_path / "home" / "bin" / "native" / "1.1.0" / _EXT.member.path
        assert wheel.read_bytes() == _WHEEL
        assert requirements == (f"omnia-ext-mlx @ {wheel.resolve().as_uri()} "
                                f"--hash=sha256:{_EXT.sha256}\n")
        assert python.parent.parent == env.root

    def test_the_artifacts_folder_is_read_first(self, tmp_path):
        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        (artifacts / _EXT.filename).write_bytes(_WHEEL)
        fetch, pip = RecordingFetch(), RecordingPip()

        _with_pip(tmp_path, fetch, pip, artifacts).install("mlx", InstallPlan((_EXT,)), _ENV)

        wheel = tmp_path / "home" / "bin" / "native" / "1.1.0" / _EXT.member.path
        assert wheel.read_bytes() == _WHEEL and len(pip.installs) == 1
        assert fetch.assets == []

    def test_an_artifact_of_another_sha256_is_refused(self, tmp_path):
        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        (artifacts / _EXT.filename).write_bytes(b"another build")
        pip = RecordingPip()

        with pytest.raises(FetchError, match="is not the pinned"):
            _with_pip(tmp_path, RecordingFetch(), pip, artifacts).install(
                "mlx", InstallPlan((_EXT,)), _ENV)
        assert pip.installs == []

    def test_the_artifacts_folder_comes_from_its_environment_variable(self, tmp_path,
                                                                      monkeypatch):
        monkeypatch.setenv(EngineInstaller.ARTIFACTS_ENV, str(tmp_path / "a"))

        installer = EngineInstaller(tmp_path / "h", tmp_path / "m", "0.7.0", tmp_path / "s")

        assert installer._artifacts_dir == tmp_path / "a"
