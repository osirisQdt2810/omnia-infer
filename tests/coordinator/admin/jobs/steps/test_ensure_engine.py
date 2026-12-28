"""``EnsureEngineStep``: an operator's own binary (D7) waives the whole install — a ``prepare``
of llama.cpp with ``[devices] operator_binaries.llamacpp`` set never reaches the installer. Where
an engine cannot run here, the model's next one is installed."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from omnia_infer.coordinator.admin.jobs.base import CancelToken, MonotonicProgress
from omnia_infer.coordinator.admin.jobs.steps.ensure_engine import EnsureEngineStep
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.library.install.engine import CannotImport
from omnia_infer.library.install.state.engines import InstallRecord


class PoisonInstaller:
    def install(self, *args, **kwargs):
        raise AssertionError("an operator binary must never reach the installer")


async def test_an_operator_binary_skips_the_install_and_is_recorded(tmp_path):
    env = Environment(Platform("linux", "x86_64", "cuda"), MemoryModel("discrete", 32768),
                      operator_binaries={"llamacpp": str(tmp_path / "llama-server")})
    install_record = InstallRecord(tmp_path / "installed.json")
    step = EnsureEngineStep("llamacpp", "gpu", env, PoisonInstaller(), install_record, "0.6.0")

    await step.run(MonotonicProgress(), CancelToken())

    entry = install_record.read()["llamacpp"]
    assert entry.env == "operator" and entry.modes == ("gpu",)


async def test_adopting_a_second_mode_keeps_the_first(tmp_path):
    env = Environment(Platform("linux", "x86_64", "cuda"), MemoryModel("discrete", 32768),
                      operator_binaries={"llamacpp": str(tmp_path / "llama-server")})
    install_record = InstallRecord(tmp_path / "installed.json")
    for mode in ("cpu", "gpu"):
        await EnsureEngineStep("llamacpp", mode, env, PoisonInstaller(), install_record,
                              "0.6.0").run(MonotonicProgress(), CancelToken())

    assert install_record.read()["llamacpp"].modes == ("cpu", "gpu")


class _FakePipProcess:
    """A fake pip process: already exited 0, with nothing on stdout — no real network or
    subprocess, but the REAL ``SubprocessPipRunner.install()`` runs, calling its own
    ``progress`` exactly as it would against a real pip."""

    stdout = ()
    returncode = 0

    def wait(self):
        return self.returncode

    def poll(self):
        return self.returncode


def _fake_venv(python_executable: Path, dest: Path) -> None:
    dest.mkdir(parents=True)
    (dest / ("Scripts" if os.name == "nt" else "bin")).mkdir()


class _FakeProvisioner:
    """Hands back the running interpreter with no real host-matching or fetch: sentence_onnx's
    own ``PythonRequirement`` step is not what this test is for (``tests/install/env/
    test_python_provisioner.py`` covers it directly)."""

    def provision(self, requirement, env, runtime_dir, *, progress):
        progress(100, 100)
        return Path(sys.executable)


async def test_a_pip_based_install_reports_progress_through_env_builder_and_pip_runner(
        tmp_path, monkeypatch):
    """The real bug: ``SubprocessPipRunner.install()`` called its own ``progress`` with a
    single argument (a 0-100 percent) while ``EnsureEngineStep`` (through ``EngineInstaller``)
    always calls it with ``(done, total)`` — every real pip-based engine install (vLLM,
    diffusers, a fresh faster-whisper) crashed with a ``TypeError`` before a single package was
    even downloaded. Only the OS process is faked here (``subprocess.Popen``); ``EnvBuilder``
    and the real ``SubprocessPipRunner`` run unchanged, so the actual contract is exercised."""
    import omnia_infer
    from omnia_infer.library.install.engine import EngineInstaller
    from omnia_infer.library.install.env import builder as env_builder_module
    from omnia_infer.library.install.env.builder import EnvBuilder, LockSelector

    monkeypatch.setattr(env_builder_module.subprocess, "Popen",
                        lambda *a, **k: _FakePipProcess())

    lock = tmp_path / "locks" / "sentence_onnx" / "linux-x86_64-cpu.txt"
    lock.parent.mkdir(parents=True)
    lock.write_text("", encoding="utf-8")

    installer = EngineInstaller(
        tmp_path / "home", tmp_path / "models", "0.6.1",
        Path(omnia_infer.__file__).parent,
        env_builder=EnvBuilder(create_venv=_fake_venv),
        provisioner=_FakeProvisioner(),
        lock_selector=LockSelector(tmp_path / "locks"))
    env = Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("unified", 16384))
    install_record = InstallRecord(tmp_path / "installed.json")
    progress = MonotonicProgress()

    step = EnsureEngineStep("sentence_onnx", "cpu", env, installer, install_record, "0.6.1")
    await step.run(progress, CancelToken())  # must not raise

    assert progress.value == 100.0
    assert install_record.read()["sentence_onnx"].modes == ("cpu",)


class _CancelledMidPip:
    """A pip that has reached two of the lock's three packages when the job is cancelled."""

    def __init__(self, cancel):
        self._cancel = cancel
        self.terminated = False

    @property
    def stdout(self):
        yield "Collecting a==1.0 (from -r lock.txt (line 1))\n"
        yield "Collecting b==1.0 (from -r lock.txt (line 4))\n"
        self._cancel()
        yield "  Downloading b-1.0-py3-none-any.whl (900.0 MB)\n"
        yield "Collecting c==1.0 (from -r lock.txt (line 7))\n"

    def terminate(self):
        self.terminated = True

    def wait(self):
        return -15

    def poll(self):
        return -15


async def test_cancelling_a_prepare_mid_install_ends_cancelled_and_leaves_no_env(
        tmp_path, monkeypatch):
    """The smoke test's bug: a cancelled prepare ended ``failed``/``engine_error``. It is
    ``cancelled`` with no error code, and the half-built env is gone."""
    import omnia_infer
    from omnia_infer.coordinator.admin.jobs.board import JobBoard
    from omnia_infer.library.install.engine import EngineInstaller
    from omnia_infer.library.install.env import builder as env_builder_module
    from omnia_infer.library.install.env.builder import EnvBuilder, LockSelector
    from tests.helpers import until

    board = JobBoard()
    holder = {}
    monkeypatch.setattr(env_builder_module.subprocess, "Popen",
                        lambda *a, **k: _CancelledMidPip(lambda: board.cancel(holder["id"])))
    lock = tmp_path / "locks" / "sentence_onnx" / "linux-x86_64-cpu.txt"
    lock.parent.mkdir(parents=True)
    lock.write_text("a==1.0 \\\n    --hash=sha256:00\nb==1.0 \\\n    --hash=sha256:11\n"
                    "c==1.0 \\\n    --hash=sha256:22\n", encoding="utf-8")
    home = tmp_path / "home"
    installer = EngineInstaller(
        home, tmp_path / "models", "0.7.0", Path(omnia_infer.__file__).parent,
        env_builder=EnvBuilder(create_venv=_fake_venv), provisioner=_FakeProvisioner(),
        lock_selector=LockSelector(tmp_path / "locks"))
    env = Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("unified", 16384))
    install_record = InstallRecord(tmp_path / "installed.json")

    job = board.submit("prepare", "all-minilm-l6-v2", [EnsureEngineStep(
        "sentence_onnx", "cpu", env, installer, install_record, "0.7.0")])
    holder["id"] = job.id
    await until(lambda: job.state not in ("queued", "running"))

    assert (job.state, job.error_code, job.message) == ("cancelled", None, "")
    engine_dir = home / "engines" / "sentence_onnx"
    assert not (engine_dir / "env").exists() and not (engine_dir / "env.staging").exists()
    assert "sentence_onnx" not in install_record.read()
    assert 0 < job.percent < 100, "the bar showed how far pip got before the cancel"


class _NoVision:
    """A machine where one engine cannot run."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def install(self, engine, plan, env, **_kwargs):
        self.asked.append(engine)
        if engine == "apple_vision":
            raise CannotImport("ImportError: no Vision")


async def test_where_one_cannot_run_the_next_is_prepared_and_the_log_says_so(tmp_path, caplog):
    env = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
    record, installer = InstallRecord(tmp_path / "installed.json"), _NoVision()
    progress = MonotonicProgress()
    await EnsureEngineStep(
        "apple_vision", "cpu", env, installer, record, "1.8.0",
        next_engine=lambda: "rapidocr" if record.unable("apple_vision") else "apple_vision",
    ).run(progress, CancelToken())

    assert installer.asked == ["apple_vision", "rapidocr"] and progress.value == 100.0
    assert record.unable("apple_vision") and record.read()["rapidocr"].modes == ("cpu",)
    assert "apple_vision cannot run here (ImportError: no Vision); rapidocr is prepared " \
           "instead" in caplog.text


async def test_the_job_fails_with_the_reason_where_there_is_no_other(tmp_path):
    env = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
    record = InstallRecord(tmp_path / "installed.json")
    with pytest.raises(CannotImport, match="no Vision"):
        await EnsureEngineStep("apple_vision", "cpu", env, _NoVision(), record, "1.8.0").run(
            MonotonicProgress(), CancelToken())
    assert record.unable("apple_vision") == "ImportError: no Vision"
