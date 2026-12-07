"""``EngineInstaller``: an :class:`~omnia_infer.inference.engines.requirements.InstallPlan` -> an installed
:class:`~omnia_infer.install.env.EngineEnv`.

Runs ONLY inside ``prepare`` (§2.6): it never fetches a model's weights (``PinnedFetch`` is
used only for the install plan's OWN requirements — a binary archive, GPU libraries — never a
model's assets), so no client of a server can trigger an environment install through a pick.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from omnia_infer.inference.catalog import PinnedAsset
from omnia_infer.inference.engines.launch import EngineEnv
from omnia_infer.install.binaries.cuda_libs import CudaLibsPins
from omnia_infer.install.binaries.llamacpp_builds import LlamaCppBuilds
from omnia_infer.install.disk_space import DiskSpace
from omnia_infer.install.env.env_builder import EnvBuilder
from omnia_infer.install.env.lock_selector import LockSelector
from omnia_infer.install.env.python_provisioner import PythonProvisioner
from omnia_infer.install.env.worker_package import WorkerPackage
from omnia_infer.install.fetch.fetch_progress import FetchProgress, no_progress
from omnia_infer.install.fetch.pinned_fetch import PinnedFetch

if TYPE_CHECKING:
    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.engines.requirements import InstallPlan


class LockMissing(RuntimeError):
    """No lock file for this (engine, platform, accelerator): the mode is unsupported."""


class EngineInstaller:
    def __init__(self, home_root: Path, model_cache: Path, server_version: str,
                server_source: Path, client_source: Path, *,
                env_builder: Optional[EnvBuilder] = None,
                provisioner: Optional[PythonProvisioner] = None,
                lock_selector: Optional[LockSelector] = None,
                fetch: Optional[PinnedFetch] = None,
                disk_space: Optional[DiskSpace] = None) -> None:
        self._home_root = home_root
        self._model_cache = model_cache
        self._worker_package = WorkerPackage(server_version, server_source, client_source)
        self._env_builder = env_builder or EnvBuilder()
        self._provisioner = provisioner or PythonProvisioner()
        self._lock_selector = lock_selector or LockSelector()
        self._fetch = fetch or PinnedFetch()
        self._disk_space = disk_space or DiskSpace()

    def install(self, engine_name: str, plan: "InstallPlan", env: "Environment", *,
               progress: FetchProgress = no_progress,
               cancelled: Callable[[], bool] = lambda: False) -> EngineEnv:
        """Build (or reuse) ``engine_name``'s own venv/binary from ``plan``'s requirements."""
        from omnia_infer.inference.engines.requirements import (
            BinaryRequirement,
            GpuLibsRequirement,
            PipLockRequirement,
            PythonRequirement,
        )

        self._disk_space.require(self._home_root, plan.total_mib * 1_000_000)
        engine_root = self._home_root / "engines" / engine_name
        env_root = engine_root / "env"
        library_dirs: list[str] = []
        python_executable = Path(sys.executable)
        for step in plan.steps:
            if isinstance(step, PythonRequirement):
                python_executable = self._provisioner.provision(
                    step, env, self._home_root / "runtime", progress=progress)
            elif isinstance(step, PipLockRequirement):
                self._build_pip_env(step, env_root, python_executable, progress, cancelled)
            elif isinstance(step, BinaryRequirement):
                env_root = self._install_binary(engine_root, env_root, step, progress)
            elif isinstance(step, GpuLibsRequirement):
                library_dirs.append(str(self._install_gpu_libs(step, progress)))
        return EngineEnv(env_root, self._model_cache, tuple(library_dirs))

    def _build_pip_env(self, step, env_root: Path, python_executable: Path,
                      progress: FetchProgress, cancelled: Callable[[], bool]) -> None:
        lock = self._lock_selector.path_for(step.engine, step.os, step.arch, step.accelerator)
        if not lock.is_file():
            raise LockMissing(f"no lock for {step.engine} on {step.os}/{step.arch}/"
                              f"{step.accelerator}")
        self._env_builder.build(env_root, python_executable, lock, progress=progress,
                                cancelled=cancelled)
        self._worker_package.install_into(EngineEnv(env_root, self._model_cache),
                                          self._home_root / "runtime")

    def _install_binary(self, engine_root: Path, env_root: Path, step,
                       progress: FetchProgress) -> Path:
        archive_path = engine_root / "download" / self._filename(step.url)
        self._fetch.fetch(PinnedAsset(step.url, step.size_mib * 1_000_000, step.sha256),
                          archive_path, progress)
        LlamaCppBuilds.install(step.binary_path, archive_path, env_root)
        return env_root

    def _install_gpu_libs(self, step, progress: FetchProgress) -> Path:
        # Shared across every engine that needs it (§2.4 "Download economy"): preparing a
        # second engine that needs the same CUDA runtime must not re-download or re-fetch it.
        target = self._home_root / "bin" / "cuda" / step.version
        if target.is_dir() and any(target.iterdir()):
            progress(step.size_mib * 1_000_000, step.size_mib * 1_000_000)
            return target
        archive_path = self._home_root / "bin" / "cuda" / "download" / self._filename(step.url)
        self._fetch.fetch(PinnedAsset(step.url, step.size_mib * 1_000_000, step.sha256),
                          archive_path, progress)
        return CudaLibsPins.install(step.version, archive_path, self._home_root / "bin" / "cuda")

    @staticmethod
    def _filename(url: str) -> str:
        return url.split("?")[0].rsplit("/", 1)[-1]
