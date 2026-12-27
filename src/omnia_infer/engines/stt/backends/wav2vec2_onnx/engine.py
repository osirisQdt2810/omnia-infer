"""wav2vec2 on onnxruntime: a phoneme recogniser on a CPU, served by ``python -m
omnia_infer.engines.stt.worker --engine wav2vec2_onnx`` (1.2, D46). It hears sounds, not words: its
replies carry IPA phonemes and, for a request's ``reference_text``, the phonemes that text
should sound like, from the G2P ``OMNIA_INFER_G2P`` picks (put on the worker's command line as
``--g2p``, so the choice shows in the model's log).

CPU mode on macOS/arm64 only in 1.2. Its env holds onnxruntime, numpy, PyAV and
espeakng-loader (the same pin as Kokoro's). Model options sit in the variant's
``additional_config`` (``stt.wav2vec2_onnx``: ``model_file``, ``inventory``, ``masks``,
``g2p_voices``, ``window_seconds``, ``pad_seconds``).

Holds: ``Wav2Vec2OnnxOptions``, ``Wav2Vec2OnnxEngine``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

from omnia_infer import envs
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
        "wav2vec2_onnx", env.platform.os, env.platform.arch, "cpu", download_mib=60)))


@dataclasses.dataclass(frozen=True)
class Wav2Vec2OnnxOptions:
    #: The model's folder under ``<models>/stt`` (``"<id>"``: the ONNX file, the vocabulary and
    #: the G2P's dictionary inside it), or an absolute path.
    model: str
    #: Threads for the model; 0: onnxruntime's default.
    cpu_threads: int = 0
    #: The spoken language, forced ("en" for an English-only model); "" lets it be.
    language: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>"')
        if self.cpu_threads < 0:
            raise ValueError("cpu_threads must be 0 or more")


@register_engine("wav2vec2_onnx")
class Wav2Vec2OnnxEngine(SpeechToTextEngine):
    label: ClassVar[str] = "wav2vec2-onnx"
    Options = Wav2Vec2OnnxOptions
    word_timestamps: ClassVar[bool] = False

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.CPU, _plan, PlatformPattern("macos", "arm64")),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        return WorkerLaunch(argv=self._worker_argv(
            model, env, port, self.model_dir(options.model, env),
            "--cpu-threads", str(options.cpu_threads), "--g2p", envs.OMNIA_INFER_G2P,
            *self._language_flag(options.language)))

    def weights_options(self, weights_dir, variant) -> dict:
        return {"model": weights_dir.name}
