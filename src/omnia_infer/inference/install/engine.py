"""Preparing one engine: an :class:`~omnia_infer.inference.engines.requirements.InstallPlan` -> an
installed :class:`~omnia_infer.inference.engines.launch.EngineEnv`, and removing it again.

    EngineInstaller    runs a plan: Python, the locked pip install, binaries, GPU libraries,
                       then the extension wheels (D41)
    EngineUninstaller  deletes an engine's own env (Windows waits for files to unlock)
    LockMissing        no lock file for this (engine, platform, accelerator)
    EngineUnusable     an engine's build that cannot run here, with a stable reason code
    LlamaCppBuilds     unpacks a fetched llama.cpp release archive, finds its binary
    CudaLibsPins       unpacks the shared CUDA runtime's wheel, keeping only its libraries

Runs ONLY inside ``prepare`` (§2.6): it never fetches a model's weights (``PinnedFetch`` is used
only for the install plan's OWN requirements — a binary archive, GPU libraries, an extension
wheel — never a model's assets), so no client of a server can trigger an environment install
through a pick. The pin data itself (URL, size, SHA-256) lives with the engine that declared
it; the CUDA runtime is fetched once under ``bin/cuda/<ver>/`` and shared (§2.4 "Download
economy").
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Callable, Iterable, Optional

from omnia_infer import envs
from omnia_infer.devices.support import Reason
from omnia_infer.inference.catalog import PinnedAsset
from omnia_infer.inference.engines.launch import EngineEnv
from omnia_infer.inference.install.disk_space import DiskSpace
from omnia_infer.inference.install.env.builder import EnvBuildCancelled, EnvBuilder, LockSelector
from omnia_infer.inference.install.env.python_provisioner import PythonProvisioner
from omnia_infer.inference.install.env.worker_package import WorkerPackage
from omnia_infer.inference.install.fetch.archive import Archive
from omnia_infer.inference.install.fetch.pinned import (
    CombinedProgress,
    FetchError,
    FetchProgress,
    PinnedFetch,
    no_progress,
)

if TYPE_CHECKING:
    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.engines.requirements import InstallPlan


class EngineUnusable(RuntimeError):
    """A llama-server that cannot run here: a stable ``reason_code`` (``glibc_too_old`` or
    ``engine_unusable``) and an English message saying why."""

    def __init__(self, message: str, reason_code: str = Reason.ENGINE_UNUSABLE) -> None:
        super().__init__(message)
        self.reason_code = reason_code


class LlamaCppBuilds:
    @staticmethod
    def install(binary_path: str, archive: Path, dest: Path) -> Path:
        """Unpack ``archive`` (already fetched and verified) into ``dest``; the runnable
        binary's own path, made executable.

        Raises:
            EngineUnusable: the unpacked archive has no file at ``binary_path``.
        """
        Archive(archive).unpack(dest)
        binary = dest / binary_path
        if not binary.is_file():
            raise EngineUnusable(f"the unpacked build has no {binary_path}")
        if os.name != "nt":
            mode = binary.stat().st_mode
            binary.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return binary


class CudaLibsPins:
    @staticmethod
    def wanted(member: str) -> bool:
        """Whether a wheel's ``member`` is one of the libraries kept: a shared library in an
        ``nvidia/<package>/lib`` or ``bin`` folder."""
        parts = PurePosixPath(member).parts
        if len(parts) != 4 or parts[0] != "nvidia" or parts[2] not in ("lib", "bin"):
            return False
        name = parts[3]
        return name.endswith(".dll") or ".so" in name

    @classmethod
    def install(cls, version: str, wheel: Path, dest: Path) -> Path:
        """Unpack ``wheel``'s wanted members into ``dest/<version>/``; that folder's path."""
        target = dest / version
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(wheel) as bundle:
            for name in bundle.namelist():
                if cls.wanted(name):
                    (target / Path(name).name).write_bytes(bundle.read(name))
        return target


class LockMissing(RuntimeError):
    """No lock file for this (engine, platform, accelerator): the mode is unsupported."""


class EngineInstaller:
    #: A folder whose wheels (by file name, with the pinned sha256) are installed instead of
    #: downloading them (``envs.OMNIA_INFER_ARTIFACTS_DIR``): an offline host, or a build of an
    #: unreleased extension (``scripts/build_wheels.py --out``).
    ARTIFACTS_ENV = "OMNIA_INFER_ARTIFACTS_DIR"

    def __init__(self, home_root: Path, model_cache: Path, server_version: str,
                server_source: Path, *,
                env_builder: Optional[EnvBuilder] = None,
                provisioner: Optional[PythonProvisioner] = None,
                lock_selector: Optional[LockSelector] = None,
                fetch: Optional[PinnedFetch] = None,
                disk_space: Optional[DiskSpace] = None,
                artifacts_dir: Optional[Path] = None) -> None:
        offline = envs.OMNIA_INFER_ARTIFACTS_DIR
        self._artifacts_dir = artifacts_dir or (Path(offline) if offline else None)
        self._home_root = home_root
        self._model_cache = model_cache
        self._worker_package = WorkerPackage(server_version, server_source)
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
            ExtensionRequirement,
            GpuLibsRequirement,
            PipLockRequirement,
            PythonRequirement,
        )

        self._disk_space.require(self._home_root, plan.total_mib * 1_000_000)
        engine_root = self._home_root / "engines" / engine_name
        env_root = engine_root / "env"
        library_dirs: list[str] = []
        binary_path = ""
        python_executable = Path(sys.executable)
        # One bar over the whole plan, each step's share by its download size: the first step
        # finishing (a Python already present, say) is not the whole install.
        overall = CombinedProgress(progress, [step.size_mib for step in plan.steps])
        for index, step in enumerate(plan.steps):
            if cancelled():
                raise EnvBuildCancelled("the install was cancelled")
            part = overall.part(index)
            if isinstance(step, PythonRequirement):
                python_executable = self._provisioner.provision(
                    step, env, self._home_root / "runtime", progress=part)
            elif isinstance(step, PipLockRequirement):
                self._build_pip_env(step, env_root, python_executable, part, cancelled)
            elif isinstance(step, BinaryRequirement):
                env_root = self._install_binary(engine_root, env_root, step, part, cancelled)
                binary_path = step.binary_path
            elif isinstance(step, GpuLibsRequirement):
                library_dirs.append(str(self._install_gpu_libs(step, part, cancelled)))
            elif isinstance(step, ExtensionRequirement):
                self._install_extension(step, engine_root, env_root, part, cancelled)
        return EngineEnv(env_root, self._model_cache, tuple(library_dirs), binary_path)

    def refresh_worker_package(self, engine_names: Iterable[str]) -> list[str]:
        """Point every named engine's existing venv at THIS version's worker package: a venv
        prepared by an older version keeps a ``.pth`` naming that version's copy, whose worker
        module paths may be gone, so every model already prepared would fail to start (the
        launch argv itself is built at launch time). Idempotent; an engine with no venv of its
        own (a binary, e.g. llama.cpp) is skipped. The engines re-pointed, in order."""
        refreshed = []
        for name in engine_names:
            env = EngineEnv(self._home_root / "engines" / name / "env", self._model_cache)
            if env.installed:
                self._worker_package.install_into(env, self._home_root / "runtime")
                refreshed.append(name)
        return refreshed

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

    def _install_extension(self, step, engine_root: Path, env_root: Path,
                           progress: FetchProgress, cancelled: Callable[[], bool]) -> None:
        """One of our wheels into the venv the lock step built: fetched (or taken from the
        artifacts folder) and verified by size and sha256, then ``pip install --no-deps
        --require-hashes``.

        Raises:
            FetchError: the wheel (downloaded, or the artifacts folder's) is not the pinned one.
        """
        wheel = engine_root / "download" / step.filename
        wheel.parent.mkdir(parents=True, exist_ok=True)
        local = self._artifacts_dir / step.filename if self._artifacts_dir else None
        if local is not None and local.is_file():
            data = local.read_bytes()
            if (len(data), hashlib.sha256(data).hexdigest()) != (step.wheel_bytes, step.sha256):
                raise FetchError(f"{local} is not the pinned {step.filename}: its size or "
                                 f"SHA-256 does not match {step.sha256}")
            shutil.copyfile(local, wheel)
        self._fetch.fetch(PinnedAsset(step.url, step.wheel_bytes, step.sha256), wheel, progress,
                          cancelled=cancelled)
        requirements = wheel.with_name(f"{wheel.name}.requirements.txt")
        requirements.write_text(f"{step.package} @ {wheel.resolve().as_uri()} "
                                f"--hash=sha256:{step.sha256}\n", encoding="utf-8")
        self._env_builder.add(env_root, requirements, progress=progress, cancelled=cancelled)

    def _install_binary(self, engine_root: Path, env_root: Path, step,
                       progress: FetchProgress, cancelled: Callable[[], bool]) -> Path:
        archive_path = engine_root / "download" / self._filename(step.url)
        self._fetch.fetch(PinnedAsset(step.url, step.archive_bytes, step.sha256),
                          archive_path, progress, cancelled=cancelled)
        LlamaCppBuilds.install(step.binary_path, archive_path, env_root)
        return env_root

    def _install_gpu_libs(self, step, progress: FetchProgress,
                         cancelled: Callable[[], bool]) -> Path:
        # Shared across every engine that needs it (§2.4 "Download economy"): preparing a
        # second engine that needs the same CUDA runtime must not re-download or re-fetch it.
        target = self._home_root / "bin" / "cuda" / step.version
        if target.is_dir() and any(target.iterdir()):
            progress(step.wheel_bytes, step.wheel_bytes)
            return target
        archive_path = self._home_root / "bin" / "cuda" / "download" / self._filename(step.url)
        self._fetch.fetch(PinnedAsset(step.url, step.wheel_bytes, step.sha256),
                          archive_path, progress, cancelled=cancelled)
        return CudaLibsPins.install(step.version, archive_path, self._home_root / "bin" / "cuda")

    @staticmethod
    def _filename(url: str) -> str:
        return url.split("?")[0].rsplit("/", 1)[-1]


class EngineUninstaller:
    #: How long a removal retries on Windows, where a just-stopped worker's DLLs can still be
    #: briefly locked by the OS after the process has exited.
    retry_seconds: float = 5.0

    def uninstall(self, engine_root: Path) -> None:
        deadline = time.monotonic() + self.retry_seconds
        while True:
            try:
                shutil.rmtree(engine_root, ignore_errors=False)
                return
            except FileNotFoundError:
                return
            except OSError:
                if time.monotonic() >= deadline:
                    shutil.rmtree(engine_root, ignore_errors=True)
                    return
                time.sleep(0.2)
