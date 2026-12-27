"""Kokoro-82M: CPU everywhere; CUDA on GPU; Metal declared ``viable=False`` (measured slower
than the CPU on Apple GPUs, Omnia's own measurement — reconfirm before its chip stops being
greyed, §7).

Holds: ``KokoroOptions``, ``KokoroEngine``.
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

#: kokoro's checked-in locks are all resolved for exactly this interpreter (``uv pip compile
#: --python-version 3.12``, every platform): a gateway running any other Python must get a
#: provisioned 3.12 instead of handing its own interpreter to pip.
_PYTHON_RANGE = PythonRequirement((3, 12), (3, 13))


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
        argv = (str(env.python), "-m", "omnia_infer.engines.tts.worker", "--engine", "kokoro",
               "--model-dir", str(model_dir), "--model-id", model.id, "--host", "127.0.0.1",
               "--port", str(port))
        return WorkerLaunch(argv=argv)
