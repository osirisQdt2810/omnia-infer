"""``EnvBuilder``: a venv plus ``pip install --require-hashes --no-deps``, atomically.

Staged beside the final directory and renamed into place only once pip succeeds, so a killed
build never leaves a half-installed env that looks installed. ``PipRunner`` is the one seam a
test fakes (§3.1): it drives ``progress`` to its total and can be made to raise on cancel, with
no real network or subprocess involved.

``progress`` is a :data:`~omnia_infer.install.fetch.fetch_progress.FetchProgress`
(``(done, total)``), the ONE shape every step of an install reports through — a
``PythonRequirement``'s fetch, a ``PipLockRequirement``'s own install, a ``GpuLibsRequirement``'s
download (``EngineInstaller.install`` passes the very same callback to all three, unchanged).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional, Protocol

from omnia_infer.install.fetch.fetch_progress import FetchProgress, no_progress


class EnvBuildError(RuntimeError):
    """The venv or the install failed; nothing usable was left in place."""


class EnvBuildCancelled(EnvBuildError):
    """Asked to stop partway; the half-built env was removed."""


class PipRunner(Protocol):
    def install(self, python: Path, lock_file: Path, *, cwd: Optional[Path],
               progress: FetchProgress, cancelled: Callable[[], bool]) -> None: ...


class SubprocessPipRunner:
    """Runs ``<python> -m pip install --require-hashes --no-deps -r <lock>`` as a child process.

    Progress is coarse (0 at the start, its total on success): pip gives no reliable byte-level
    stream without ``--report``, which only lands once the whole install is done. Cancellable:
    between output lines, ``cancelled()`` is polled, and the process is killed when it returns
    True.
    """

    #: How many of pip's own non-empty lines a failure keeps, to say why instead of only an
    #: exit code (§3.1): long enough to catch an "ERROR: ..." a few lines above pip's own
    #: summary, short enough to stay readable in a job's one-line failure message.
    _TAIL_LINES = 20

    def install(self, python: Path, lock_file: Path, *, cwd: Optional[Path] = None,
               progress: FetchProgress = no_progress,
               cancelled: Callable[[], bool] = lambda: False) -> None:
        process = subprocess.Popen(
            [str(python), "-m", "pip", "install", "--require-hashes", "--no-deps", "-r",
             str(lock_file)], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True)
        progress(0, 100)
        tail: list[str] = []
        try:
            if process.stdout is not None:
                for line in process.stdout:
                    if line.strip():
                        tail.append(line.strip())
                        del tail[:-self._TAIL_LINES]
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
        progress(100, 100)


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
