"""silero: whether a live recording is speech (kind ``vad``, 1.7, D52), served by ``python
-m omnia_infer.engines.vad.worker``: Silero VAD on ONNX Runtime, every platform's CPU (a window
takes a tenth of a millisecond: a GPU has nothing to give).

It runs from ``sentence_onnx``'s checked-in locks: the same ONNX Runtime and numpy, resolved and
tested on every platform already, so the model brings no lock of its own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.agent.launch import WorkerLaunch
from omnia_infer.core.devices.machine import PlatformPattern
from omnia_infer.engines.base import VoiceActivityEngine, register_engine
from omnia_infer.engines.platform_build import PlatformBuild
from omnia_infer.engines.requirements import (
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)

if TYPE_CHECKING:
    from omnia_infer.core.contracts.agent.launch import EngineEnv, ServedModel
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.machine import Environment

#: The locks are resolved for exactly this interpreter.
_PYTHON_RANGE = PythonRequirement((3, 13), (3, 14))


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "sentence_onnx", env.platform.os, env.platform.arch, "cpu", download_mib=30)))


@register_engine("silero")
class SileroEngine(VoiceActivityEngine):
    label: ClassVar[str] = "voice activity"

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.CPU, _plan, PlatformPattern.ANY),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        from omnia_infer import envs

        argv = (str(env.python), "-m", "omnia_infer.engines.vad.worker",
                "--model-dir", str(env.model_cache / "vad" / model.id), "--model-id", model.id,
                "--detector", envs.OMNIA_INFER_VAD_DETECTOR,
                "--host", "127.0.0.1", "--port", str(port))
        return WorkerLaunch(argv=argv)
