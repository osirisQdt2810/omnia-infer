"""``EnvBuilder``: a venv plus ``pip install --require-hashes --no-deps``, atomically.

Staged beside the final directory and renamed into place only once pip succeeds, so a killed
build never leaves a half-installed env that looks installed. ``PipRunner`` is the one seam a
test fakes (§3.1): it drives ``progress`` to 100 and can be made to raise on cancel, with no
real network or subprocess involved.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional, Protocol


class EnvBuildError(RuntimeError):
    """The venv or the install failed; nothing usable was left in place."""


class EnvBuildCancelled(EnvBuildError):
    """Asked to stop partway; the half-built env was removed."""


class PipRunner(Protocol):
    def install(self, python: Path, lock_file: Path, *, cwd: Optional[Path],
               progress: Callable[[float], None], cancelled: Callable[[], bool]) -> None: ...


class SubprocessPipRunner:
    """Runs ``<python> -m pip install --require-hashes --no-deps -r <lock>`` as a child process.

    Progress is coarse (0 at the start, 100 on success): pip gives no reliable byte-level stream
    without ``--report``, which only lands once the whole install is done. Cancellable: between
    output lines, ``cancelled()`` is polled, and the process is killed when it returns True.
    """

    def install(self, python: Path, lock_file: Path, *, cwd: Optional[Path] = None,
               progress: Callable[[float], None] = lambda p: None,
               cancelled: Callable[[], bool] = lambda: False) -> None:
        process = subprocess.Popen(
            [str(python), "-m", "pip", "install", "--require-hashes", "--no-deps", "-r",
             str(lock_file)], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True)
        progress(0.0)
        try:
            if process.stdout is not None:
                for _line in process.stdout:
                    if cancelled():
                        process.terminate()
                        raise EnvBuildCancelled("the install was cancelled")
            code = process.wait()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if code != 0:
            raise EnvBuildError(f"pip exited with code {code}")
        progress(100.0)


class EnvBuilder:
    def __init__(self, pip_runner: Optional[PipRunner] = None,
                create_venv: Optional[Callable[[Path, Path], None]] = None) -> None:
        self._pip = pip_runner or SubprocessPipRunner()
        self._create_venv = create_venv or self._subprocess_venv

    def build(self, root: Path, python_executable: Path, lock_file: Path, *,
             progress: Callable[[float], None] = lambda p: None,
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
