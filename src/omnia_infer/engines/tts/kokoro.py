"""Kokoro-82M: CPU everywhere; CUDA on GPU; Metal declared ``viable=False`` (measured slower
than the CPU on Apple GPUs, Omnia's own measurement — reconfirm before its chip stops being
greyed, §7)."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

from omnia_infer_client.schemas.common import Mode

from omnia_infer.engines.platform_build import PlatformBuild
from omnia_infer.engines.registry import register_engine
from omnia_infer.engines.requirements import InstallPlan, PipLockRequirement, PythonRequirement
from omnia_infer.engines.tts.base import TextToSpeechEngine
from omnia_infer.engines.worker_launch import WorkerLaunch
from omnia_infer.environment import PlatformPattern

if TYPE_CHECKING:
    from omnia_infer.config.sections.served_model import ServedModel
    from omnia_infer.devices import Device
    from omnia_infer.environment import Environment
    from omnia_infer.install.env.engine_env import EngineEnv

#: kokoro needs torch < Python 3.13 at time of writing (Omnia's own measurement).
_PYTHON_RANGE = PythonRequirement((3, 10), (3, 13))


def _cpu_plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "kokoro", env.platform.os, env.platform.arch, "cpu", download_mib=900)))


def _gpu_plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "kokoro", env.platform.os, env.platform.arch, env.platform.accelerator,
        download_mib=2400)))


@dataclasses.dataclass(frozen=True)
class KokoroOptions:
    voice: str = "af_heart"
    lang_code: str = ""  # "" -> voice[:1]


@register_engine("kokoro")
class KokoroEngine(TextToSpeechEngine):
    label: ClassVar[str] = "Kokoro"
    Options = KokoroOptions

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.CPU, _cpu_plan, PlatformPattern.ANY),
        PlatformBuild(Mode.GPU, _gpu_plan, PlatformPattern(accelerator="cuda")),
        PlatformBuild(Mode.GPU, _gpu_plan, PlatformPattern(accelerator="metal"), viable=False),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        # "tts" / model.id: the same kind-named folder a fetch actually fills
        # (HomeLayout.model_dir("tts", model.id)), not a hardcoded name.
        model_dir = env.model_cache / "tts" / model.id
        argv = (str(env.python), "-m", "omnia_infer.workers.tts.tts_main", "--engine", "kokoro",
               "--model-dir", str(model_dir), "--model-id", model.id, "--host", "127.0.0.1",
               "--port", str(port))
        return WorkerLaunch(argv=argv)
