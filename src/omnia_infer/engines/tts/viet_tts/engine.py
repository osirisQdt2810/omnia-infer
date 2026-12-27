"""viet-tts (``dangvansam/viet-tts``): open Vietnamese TTS, CPU everywhere, CUDA on GPU.

Holds: ``VietTtsOptions``, ``VietTtsEngine``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.agent.launch import WorkerLaunch
from omnia_infer.core.devices.machine import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.platform_build import PlatformBuild
from omnia_infer.engines.requirements import (
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)
from omnia_infer.engines.tts.base import TextToSpeechEngine

if TYPE_CHECKING:
    from omnia_infer.core.contracts.agent.launch import EngineEnv, ServedModel
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.machine import Environment

_PYTHON_RANGE = PythonRequirement((3, 10))


def _cpu_plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "viet_tts", env.platform.os, env.platform.arch, "cpu", download_mib=2000)))


def _gpu_plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "viet_tts", env.platform.os, env.platform.arch, env.platform.accelerator,
        download_mib=2800)))


@dataclasses.dataclass(frozen=True)
class VietTtsOptions:
    voice: str = "nu-nhe-nhang"


@register_engine("viet_tts")
class VietTtsEngine(TextToSpeechEngine):
    label: ClassVar[str] = "VietTTS"
    Options = VietTtsOptions

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.CPU, _cpu_plan, PlatformPattern.ANY),
        PlatformBuild(Mode.GPU, _gpu_plan, PlatformPattern(accelerator="cuda")),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        # "tts" / model.id: the same kind-named folder a fetch actually fills
        # (HomeLayout.model_dir("tts", model.id)), not a hardcoded name.
        model_dir = env.model_cache / "tts" / model.id
        argv = (str(env.python), "-m", "omnia_infer.engines.tts.worker", "--engine",
               "viet_tts", "--model-dir", str(model_dir), "--model-id", model.id, "--host",
               "127.0.0.1", "--port", str(port))
        # ``model_dir`` is always a catalog pick's own cache folder (never a hand config, §7):
        # ``FetchWeightsStep`` already pinned the weights there, so the worker's own
        # ``download_model()`` fallback must never run.
        return WorkerLaunch(argv=argv, env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
