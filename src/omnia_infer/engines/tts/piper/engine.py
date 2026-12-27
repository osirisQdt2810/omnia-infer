"""Piper: CPU, offline, one voice per catalog model (``piper-<voice>``, §2.5).

Holds: ``PiperOptions``, ``PiperEngine``.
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

#: piper's checked-in lock is resolved for exactly this interpreter (``uv pip compile
#: --python-version 3.13``): a gateway running any other Python must get a provisioned 3.13
#: instead of handing its own interpreter to pip.
_PYTHON_RANGE = PythonRequirement((3, 13), (3, 14))


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "piper", env.platform.os, env.platform.arch, "cpu", download_mib=50)))


@dataclasses.dataclass(frozen=True)
class PiperOptions:
    #: The voice's folder under the model cache; "" uses the model's own catalog id.
    voice: str = ""


@register_engine("piper")
class PiperEngine(TextToSpeechEngine):
    label: ClassVar[str] = "Piper"
    Options = PiperOptions
    formats: ClassVar[tuple[str, ...]] = ("wav",)

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.CPU, _plan, PlatformPattern.ANY),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        # The catalog id is "piper-<voice>" (one Piper voice = one catalog model, §2.5); the
        # fetched files are named by the bare voice, under "tts"/<model.id> (the same
        # kind-named folder a fetch actually fills) — never a hardcoded "piper"/<voice>/ nest.
        stem = options.voice or model.id.removeprefix("piper-")
        voice_path = env.model_cache / "tts" / model.id / f"{stem}.onnx"
        argv = (str(env.python), "-m", "omnia_infer.engines.tts.worker", "--engine", "piper",
               "--model-dir", str(voice_path), "--model-id", model.id, "--host", "127.0.0.1",
               "--port", str(port))
        return WorkerLaunch(argv=argv)
