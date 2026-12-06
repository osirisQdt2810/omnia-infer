"""``EnsureEngineStep``: an operator's own binary (D7) waives the whole install — a ``prepare``
of llama.cpp with ``[devices] operator_binaries.llamacpp`` set never reaches the installer."""

from __future__ import annotations

from omnia_infer.environment import Environment, MemoryModel, Platform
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
