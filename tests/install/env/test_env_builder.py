"""``EnvBuilder``: a fake ``PipRunner`` drives progress to its total monotonically, as
``(done, total)`` — the one ``FetchProgress`` shape every install step reports through; cancel
kills the tree and removes the half env."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.install.env.env_builder import EnvBuildCancelled, EnvBuilder


class FakePipRunner:
    """Drives progress 0 -> 100 in fixed steps, with no real network or subprocess."""

    def __init__(self, steps=(0, 25, 50, 100), cancel_at=None):
        self.steps = steps
        self.cancel_at = cancel_at
        self.calls = []

    def install(self, python, lock_file, *, cwd, progress, cancelled):
        self.calls.append((python, lock_file))
        for value in self.steps:
            if self.cancel_at is not None and value >= self.cancel_at:
                raise RuntimeError("should have been cancelled before this point")
            progress(value, 100)
            if cancelled():
                from omnia_infer.install.env.env_builder import EnvBuildCancelled as _Cancelled
                raise _Cancelled("cancelled mid-install")


def _fake_venv(python_executable, dest: Path) -> None:
    dest.mkdir(parents=True)
    (dest / ("Scripts" if _is_windows() else "bin")).mkdir()


def _is_windows() -> bool:
    import os

    return os.name == "nt"


def test_progress_is_monotonic_and_reaches_100(tmp_path):
    seen = []
    runner = FakePipRunner()
    builder = EnvBuilder(pip_runner=runner, create_venv=_fake_venv)
    root = tmp_path / "env"
    builder.build(root, Path("python"), tmp_path / "lock.txt",
                 progress=lambda done, total: seen.append((done, total)))
    assert seen == sorted(seen)
    assert seen[-1] == (100, 100)
    assert root.is_dir()


def test_a_cancel_mid_install_removes_the_half_built_env(tmp_path):
    cancelled_flag = {"value": False}

    def runner_install(python, lock_file, *, cwd, progress, cancelled):
        progress(0, 100)
        cancelled_flag["value"] = True
        if cancelled():
            raise EnvBuildCancelled("cancelled")

    class Runner:
        install = staticmethod(runner_install)

    builder = EnvBuilder(pip_runner=Runner(), create_venv=_fake_venv)
    root = tmp_path / "env"
    with pytest.raises(EnvBuildCancelled):
        builder.build(root, Path("python"), tmp_path / "lock.txt",
                     cancelled=lambda: cancelled_flag["value"])
    assert not root.exists()
    assert not root.with_name(root.name + ".staging").exists()


def test_a_failed_venv_creation_leaves_nothing(tmp_path):
    def fails(python_executable, dest):
        raise RuntimeError("no venv module here")

    builder = EnvBuilder(create_venv=fails)
    root = tmp_path / "env"
    with pytest.raises(RuntimeError):
        builder.build(root, Path("python"), tmp_path / "lock.txt")
    assert not root.exists()
