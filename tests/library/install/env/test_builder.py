"""``LockSelector``: ``(engine, os, arch, accelerator) -> its lock file``; and ``EnvBuilder``: a
fake ``PipRunner`` drives progress to its total monotonically, as
``(done, total)`` — the one ``FetchProgress`` shape every install step reports through; cancel
kills the tree and removes the half env."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from omnia_infer.library.install.env.builder import (
    EnvBuildCancelled,
    EnvBuilder,
    EnvBuildError,
    LockSelector,
    SubprocessPipRunner,
)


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
                from omnia_infer.library.install.env.builder import (
                    EnvBuildCancelled as _Cancelled,
                )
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


class _FakeFailedPipProcess:
    """A pip that printed ``lines`` then exited 1, with no real subprocess behind it."""

    def __init__(self, lines):
        self.stdout = iter(lines)

    def wait(self):
        return 1

    def poll(self):
        return 1

    def terminate(self):
        pass

    def kill(self):
        pass


def test_a_pip_failure_surfaces_its_stderr_tail(monkeypatch, tmp_path):
    lines = [f"line {i}\n" for i in range(30)] + [
        "ERROR: Could not find a version that satisfies the requirement torch==2.9.1+cu126 "
        "(from versions: none)\n",
        "ERROR: No matching distribution found for torch==2.9.1+cu126\n",
    ]
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: _FakeFailedPipProcess(lines))

    runner = SubprocessPipRunner()
    with pytest.raises(EnvBuildError) as excinfo:
        runner.install(Path("python"), tmp_path / "lock.txt", cwd=None)

    message = str(excinfo.value)
    assert "pip exited with code 1" in message
    assert "No matching distribution found for torch==2.9.1+cu126" in message
    assert "line 0" not in message, "only the last ~20 non-empty lines belong in the error"
    assert message.count("\n") <= SubprocessPipRunner._TAIL_LINES


def test_a_checked_in_lock_exists():
    selector = LockSelector()
    assert selector.exists("faster_whisper", "linux", "x86_64", "cpu")
    path = selector.path_for("faster_whisper", "linux", "x86_64", "cpu")
    assert path.name == "linux-x86_64-cpu.txt" and path.parts[-3:-1] == ("faster_whisper", "locks")


def test_a_missing_combination_does_not_exist():
    selector = LockSelector()
    assert not selector.exists("faster_whisper", "macos", "arm64", "vulkan")


def test_a_custom_root_is_honoured(tmp_path):
    (tmp_path / "piper").mkdir()
    (tmp_path / "piper" / "linux-x86_64-cpu.txt").write_text("piper-tts\n")
    selector = LockSelector(tmp_path)
    assert selector.exists("piper", "linux", "x86_64", "cpu")


class _FakeSucceedingPipProcess(_FakeFailedPipProcess):
    def wait(self):
        return 0

    def poll(self):
        return 0


def test_pip_progress_moves_per_package_and_never_back(monkeypatch, tmp_path):
    """The smoke test's 0%-then-100% bar: progress follows the packages pip reaches."""
    lock = tmp_path / "lock.txt"
    lock.write_text("# generated\n" + "".join(
        f"pkg{i}==1.0 \\\n    --hash=sha256:{i:02d}\n    # via something\n" for i in range(4)),
        encoding="utf-8")
    lines = [f"Collecting pkg{i}==1.0 (from -r lock.txt (line {3 * i + 2}))\n"
             f"  Downloading pkg{i}-1.0-py3-none-any.whl (1.0 MB)\n" for i in range(4)]
    lines = [part + "\n" for line in lines for part in line.split("\n") if part]
    lines += ["Installing collected packages: pkg0, pkg1, pkg2, pkg3\n",
              "Successfully installed pkg0-1.0 pkg1-1.0 pkg2-1.0 pkg3-1.0\n"]
    monkeypatch.setattr(subprocess, "Popen",
                        lambda *args, **kwargs: _FakeSucceedingPipProcess(lines))
    seen = []

    SubprocessPipRunner().install(Path("python"), lock, cwd=None,
                                  progress=lambda done, total: seen.append((done, total)))

    assert SubprocessPipRunner.packages_in(lock) == 4
    assert {total for _, total in seen} == {5}
    fractions = [done for done, _ in seen]
    assert fractions == sorted(fractions)
    assert fractions[0] == 0 and fractions[-1] == 5
    assert set(fractions) == {0, 1, 2, 3, 4, 5}, "a step for every package, then the install"
