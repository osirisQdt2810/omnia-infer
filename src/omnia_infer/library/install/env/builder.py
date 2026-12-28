"""Building one engine's own venv from its checked-in lock.

    LockSelector                     (engine, os, arch, accel) -> its lock file under
                                     its engine's ``locks/``; a missing lock means the
                                     mode is unsupported, never an unhashed install. An
                                     install plan -> its fingerprint, the locks' own bytes
    PipRunner, SubprocessPipRunner   how pip is run (a seam for tests)
    EnvBuildError, EnvBuildCancelled why a build stopped
    EnvBuilder                       venv + ``pip install --require-hashes --no-deps``; ``add``
                                     installs more hashed requirements into a built one
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional, Protocol

import omnia_infer
from omnia_infer.engines.builds.requirements import (
    InstallPlan,
    PipLockRequirement,
    engine_folder,
)
from omnia_infer.library.install.fetch.pinned import FetchProgress, no_progress

#: The package: each engine's locks are package data in its own folder.
_PACKAGE = Path(omnia_infer.__file__).resolve().parent


class LockSelector:
    def __init__(self, locks_root: Optional[Path] = None) -> None:
        """``locks_root``: one folder per engine (a test's); None: each engine's own ``locks/``."""
        self._root = locks_root

    def path_for(self, engine: str, os_name: str, arch: str, accelerator: str) -> Path:
        """Raises: KeyError: no engine has that name."""
        folder = self._root / engine if self._root is not None \
            else _PACKAGE / engine_folder(engine) / "locks"
        return folder / f"{os_name}-{arch}-{accelerator}.txt"

    def exists(self, engine: str, os_name: str, arch: str, accelerator: str) -> bool:
        try:
            return self.path_for(engine, os_name, arch, accelerator).is_file()
        except KeyError:
            return False

    def fingerprint(self, plan: "InstallPlan") -> str:
        """The install plan's own fingerprint: a ``PipLockRequirement`` step's real lock file,
        hashed by its own bytes (so regenerating the SAME lock with
        ``scripts/deps/lock_engines.py`` never looks like an update, and a changed one always
        does); any other step (a binary, GPU libraries, a Python range) is pinned by its own URL
        and SHA-256 already, so its ``repr`` is as stable a fingerprint as the lock file's bytes
        would be."""
        digest = hashlib.sha256()
        for step in plan.steps:
            if isinstance(step, PipLockRequirement):
                path = self.path_for(step.engine, step.os, step.arch, step.accelerator)
                try:
                    digest.update(path.read_bytes())
                    continue
                except OSError:
                    pass  # no lock on disk (a fake selector in a test): fall back to repr, below
            digest.update(repr(step).encode("utf-8"))
        return digest.hexdigest()


class EnvBuildError(RuntimeError):
    """The venv or the install failed; nothing usable was left in place."""


class EnvBuildCancelled(EnvBuildError):
    """Asked to stop partway; the half-built env was removed."""


class PipRunner(Protocol):
    def install(self, python: Path, lock_file: Path, *, cwd: Optional[Path],
               progress: FetchProgress, cancelled: Callable[[], bool]) -> None: ...


class SubprocessPipRunner:
    """Runs ``<python> -m pip install --require-hashes --no-deps -r <lock>`` as a child process.

    Progress counts pip's own steps: one per package the lock names (pip says ``Collecting``
    as it reaches each), then the install itself, so ``(done, total)`` is packages reached over
    packages + 1. pip gives no reliable byte-level stream without ``--report``, which only lands
    once the whole install is done. Cancellable: between output lines, ``cancelled()`` is
    polled, and the process is killed when it returns True.
    """

    #: How many of pip's own non-empty lines a failure keeps, to say why instead of only an
    #: exit code (§3.1): long enough to catch an "ERROR: ..." a few lines above pip's own
    #: summary, short enough to stay readable in a job's one-line failure message.
    _TAIL_LINES = 20
    #: The lines pip prints as it reaches one requirement of the lock.
    _STEP_PREFIXES = ("Collecting ", "Processing ")
    _INSTALLING = "Installing collected packages"

    @staticmethod
    def packages_in(lock_file: Path) -> int:
        """How many requirements ``lock_file`` names: its lines that start a requirement
        (``name==version \\``, ``name @ url``), not a comment, an option or a hash."""
        try:
            lines = lock_file.read_text(encoding="utf-8").splitlines()
        except OSError:
            return 0
        return sum(1 for line in lines if line[:1].isalnum())

    def install(self, python: Path, lock_file: Path, *, cwd: Optional[Path] = None,
               progress: FetchProgress = no_progress,
               cancelled: Callable[[], bool] = lambda: False) -> None:
        process = subprocess.Popen(
            [str(python), "-m", "pip", "install", "--require-hashes", "--no-deps", "-r",
             str(lock_file)], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True)
        packages = self.packages_in(lock_file)
        total, done = packages + 1, 0
        progress(done, total)
        tail: list[str] = []
        try:
            if process.stdout is not None:
                for line in process.stdout:
                    if line.strip():
                        tail.append(line.strip())
                        del tail[:-self._TAIL_LINES]
                    if line.startswith(self._STEP_PREFIXES) and done < packages:
                        done += 1
                        progress(done - 1, total)  # reached, not yet downloaded
                    elif line.startswith(self._INSTALLING):
                        done = packages
                        progress(done, total)
                    if cancelled():
                        process.terminate()
                        raise EnvBuildCancelled("the install was cancelled")
            code = process.wait()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if code != 0:
            detail = "\n".join(tail)
            raise EnvBuildError(f"pip exited with code {code}:\n{detail}" if detail else
                                f"pip exited with code {code}")
        progress(total, total)


class EnvBuilder:
    def __init__(self, pip_runner: Optional[PipRunner] = None,
                create_venv: Optional[Callable[[Path, Path], None]] = None) -> None:
        self._pip = pip_runner or SubprocessPipRunner()
        self._create_venv = create_venv or self._subprocess_venv

    def build(self, root: Path, python_executable: Path, lock_file: Path, *,
             progress: FetchProgress = no_progress,
             cancelled: Callable[[], bool] = lambda: False) -> Path:
        """Build a venv at ``root`` from ``python_executable``, with ``lock_file``'s packages.

        Returns:
            ``root``, once the build is complete and in place.

        Raises:
            EnvBuildCancelled: ``cancelled()`` turned true partway; nothing is left at ``root``.
            EnvBuildError: the venv or the install failed.
        """
        staging = root.with_name(root.name + ".staging")
        shutil.rmtree(staging, ignore_errors=True)
        try:
            self._create_venv(python_executable, staging)
            staging_python = staging / ("Scripts/python.exe" if _is_windows()
                                        else "bin/python")
            self._pip.install(staging_python, lock_file, cwd=staging, progress=progress,
                              cancelled=cancelled)
            if cancelled():
                raise EnvBuildCancelled("the install was cancelled")
            shutil.rmtree(root, ignore_errors=True)
            staging.rename(root)
            return root
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    @staticmethod
    def _subprocess_venv(python_executable: Path, dest: Path) -> None:
        done = subprocess.run([str(python_executable), "-m", "venv", str(dest)],
                              capture_output=True, text=True)
        if done.returncode != 0:
            raise EnvBuildError(f"could not create the venv: {done.stderr or done.stdout}")


def _is_windows() -> bool:
    import os

    return os.name == "nt"
