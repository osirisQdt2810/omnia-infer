"""Preparing one engine: an :class:`~omnia_infer.engines.builds.requirements.InstallPlan` -> an
installed :class:`~omnia_infer.core.contracts.engine.launch.EngineEnv`, and removing it again.

    EngineInstaller    runs a plan: Python, the locked pip install, binaries, GPU libraries
    EngineUninstaller  deletes an engine's own env (Windows waits for files to unlock)
    LockMissing        no lock file for this (engine, platform, accelerator)
    EngineUnusable     an engine's build that cannot run here, with a stable reason code
    CannotImport       its environment cannot import what the engine needs of the system
    LlamaCppBuilds     unpacks a fetched llama.cpp release archive, finds its binary
    CudaLibsPins       unpacks the shared CUDA runtime's wheel, keeping only its libraries

Runs ONLY inside ``prepare`` (§2.6): it never fetches a model's weights (``PinnedFetch`` is used
only for the install plan's OWN requirements — a binary archive, GPU libraries —
never a model's assets), so no client of a server can trigger an environment install
through a pick. The pin data itself (URL, size, SHA-256) lives with the engine that declared
it; the CUDA runtime is fetched once under ``bin/cuda/<ver>/`` and shared (§2.4 "Download
economy").
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
import subprocess
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Callable, Iterable, Optional

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.support import Reason
from omnia_infer.engines.launch import EngineEnv
from omnia_infer.library.catalog import PinnedAsset
from omnia_infer.library.install.disk_space import DiskSpace
from omnia_infer.library.install.env.builder import EnvBuildCancelled, EnvBuilder, LockSelector
from omnia_infer.library.install.env.python_provisioner import PythonProvisioner
from omnia_infer.library.install.env.worker_package import WorkerPackage
from omnia_infer.library.install.fetch.archive import Archive
from omnia_infer.library.install.fetch.pinned import (
    CombinedProgress,
    FetchProgress,
    PinnedFetch,
    no_progress,
)

if TYPE_CHECKING:
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.engines.builds.requirements import InstallPlan
    from omnia_infer.library.install.state.engines import InstallRecord

_LOG = logging.getLogger(__name__)


class EngineUnusable(RuntimeError):
    """A llama-server that cannot run here: a stable ``reason_code`` (``glibc_too_old`` or
    ``engine_unusable``) and an English message saying why."""

    def __init__(self, message: str, reason_code: str = Reason.ENGINE_UNUSABLE) -> None:
        super().__init__(message)
        self.reason_code = reason_code


class CannotImport(EngineUnusable):
    """What an engine needs of the system (``Engine.must_import``) cannot be imported in its
    environment: another engine of the model may run it here."""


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
    def __init__(self, home_root: Path, model_cache: Path, server_version: str,
                server_source: Path, *,
                env_builder: Optional[EnvBuilder] = None,
                provisioner: Optional[PythonProvisioner] = None,
                lock_selector: Optional[LockSelector] = None,
                fetch: Optional[PinnedFetch] = None,
                disk_space: Optional[DiskSpace] = None) -> None:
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
        """Build (or reuse) ``engine_name``'s own venv/binary from ``plan``'s requirements.

        Raises:
            CannotImport: it was built and cannot run here; nothing of it is left.
        """
        from omnia_infer.engines.builds.requirements import (
            BinaryRequirement,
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
        env = EngineEnv(env_root, self._model_cache, tuple(library_dirs), binary_path)
        if why := self._unable(engine_name, env):
            shutil.rmtree(engine_root, ignore_errors=True)
            raise CannotImport(why)
        return env

    @staticmethod
    def _unable(engine_name: str, env: EngineEnv) -> str:
        """Why ``engine_name`` cannot run in ``env``: the last thing its Python says when it
        imports ``Engine.must_import``; "" where it can, and for one that asks for nothing."""
        from omnia_infer.engines.registry import ENGINES

        modules = ENGINES.get(engine_name).must_import
        if not modules:
            return ""
        tried = subprocess.run([str(env.python), "-c", f"import {', '.join(modules)}"],
                               capture_output=True, text=True)
        said = tried.stderr.strip().splitlines() or [f"exit code {tried.returncode}"]
        return said[-1] if tried.returncode else ""

    def take_over(self, record: "InstallRecord", env: "Environment") -> None:
        """An engine that was a part of another one when this machine installed that
        (``Engine.was_part_of``) takes its environment over, so nothing is prepared again. Where
        it cannot run in it, the other keeps it and goes on. Called before anything runs."""
        from omnia_infer.engines.registry import ENGINES

        installed = record.read()
        for name, engine in ENGINES.items():
            parent = next((p for p, locks in engine.was_part_of.items() if name not in installed
                           and p in installed and installed[p].lock_sha256 in locks), None)
            if parent is None or not all(engine().support(Mode(mode), env).supported
                                         for mode in installed[parent].modes):
                continue
            root, mine = (self._home_root / "engines" / owner for owner in (parent, name))
            if why := self._unable(name, EngineEnv(root / "env", self._model_cache)):
                record.mark_unable(name, why)
                continue
            if root.is_dir():
                root.rename(mine)
            record.take_over(name, parent, self._lock_selector.fingerprint(
                engine().requirements(Mode(installed[parent].modes[0]), env)))
            _LOG.warning("%s is an engine of its own now, in the environment %s had: an older "
                         "version of this server has to prepare its models again", name, parent)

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
