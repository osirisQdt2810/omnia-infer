"""``EnsureEngineStep``: an operator's own binary (D7) waives the whole install — a ``prepare``
of llama.cpp with ``[devices] operator_binaries.llamacpp`` set never reaches the installer."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from omnia_infer.devices.machine import Environment, MemoryModel, Platform
from omnia_infer.install.install_record import InstallRecord
from omnia_infer.services.jobs.job import CancelToken
from omnia_infer.services.jobs.monotonic_progress import MonotonicProgress
from omnia_infer.services.jobs.steps.ensure_engine_step import EnsureEngineStep


class PoisonInstaller:
    def install(self, *args, **kwargs):
        raise AssertionError("an operator binary must never reach the installer")


async def test_an_operator_binary_skips_the_install_and_is_recorded(tmp_path):
    env = Environment(Platform("linux", "x86_64", "cuda"), MemoryModel("discrete", 32768),
                      operator_binaries={"llamacpp": str(tmp_path / "llama-server")})
    install_record = InstallRecord(tmp_path / "installed.json")
    marked = []
    step = EnsureEngineStep("llamacpp", "gpu", env, PoisonInstaller(), install_record, "0.6.0",
                            on_success=lambda: marked.append(True))

    await step.run(MonotonicProgress(), CancelToken())

    assert marked == [True]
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
    import omnia_infer_client

    import omnia_infer
    from omnia_infer.install.engine_installer import EngineInstaller
    from omnia_infer.install.env import env_builder as env_builder_module
    from omnia_infer.install.env.env_builder import EnvBuilder
    from omnia_infer.install.env.lock_selector import LockSelector

    monkeypatch.setattr(env_builder_module.subprocess, "Popen",
                        lambda *a, **k: _FakePipProcess())

    lock = tmp_path / "locks" / "sentence_onnx" / "linux-x86_64-cpu.txt"
    lock.parent.mkdir(parents=True)
    lock.write_text("", encoding="utf-8")

    installer = EngineInstaller(
        tmp_path / "home", tmp_path / "models", "0.6.1",
        Path(omnia_infer.__file__).parent, Path(omnia_infer_client.__file__).parent,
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
