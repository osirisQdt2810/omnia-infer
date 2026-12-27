"""sherpa-onnx: int8 ONNX speech models on a CPU, served by ``python -m
omnia_infer.engines.stt.worker --engine sherpa_onnx`` (1.2, D45): Parakeet TDT (a NeMo transducer)
and Moonshine.

CPU mode on macOS/arm64 only in 1.2 (Windows and Linux have wheels; they come with a bench
there). sherpa-onnx's wheel carries its own onnxruntime. The model's family and decoding sit in
the variant's ``additional_config`` (``stt.sherpa_onnx``: ``model_type``, ``decoding``,
``max_segment_seconds``); ``options`` keep where the weights are, the threads and the language.

Holds: ``SherpaOnnxOptions``, ``SherpaOnnxEngine``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.builds.requirements import (
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)
from omnia_infer.engines.stt.base import SpeechToTextEngine

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.compatibility.environment import Environment

_PYTHON_RANGE = PythonRequirement((3, 13), (3, 14))


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "sherpa_onnx", env.platform.os, env.platform.arch, "cpu", download_mib=50)))


@dataclasses.dataclass(frozen=True)
class SherpaOnnxOptions:
    #: The weights' folder under ``<models>/stt`` (``"<id>/onnx"``), or an absolute path.
    model: str
    #: Threads for the model; 0: up to four.
    cpu_threads: int = 0
    #: The spoken language, forced ("en" for an English-only model); "" lets it be.
    language: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>"')
        if self.cpu_threads < 0:
            raise ValueError("cpu_threads must be 0 or more")


@register_engine("sherpa_onnx")
class SherpaOnnxEngine(SpeechToTextEngine):
    label: ClassVar[str] = "sherpa-onnx"
    Options = SherpaOnnxOptions

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.CPU, _plan, PlatformPattern("macos", "arm64")),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        return WorkerLaunch(argv=self._worker_argv(
            model, env, port, self.model_dir(options.model, env),
            "--cpu-threads", str(options.cpu_threads), *self._language_flag(options.language)))

    def weights_options(self, weights_dir, variant) -> dict:
        return self._folder_options(weights_dir, variant)
