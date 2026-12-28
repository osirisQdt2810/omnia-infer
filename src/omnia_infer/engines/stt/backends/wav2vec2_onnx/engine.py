"""``wav2vec2_onnx``: what the gateway knows of it: a recogniser of sounds, not words (1.2, D46).
Its replies carry IPA phonemes and, for a request's ``reference_text``, those that text should have.
On a Mac's processor only so far."""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_infer import envs
from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.stt.backends.wav2vec2_onnx.options import Wav2Vec2OnnxOptions
from omnia_infer.engines.stt.base import SpeechToTextEngine


@register_engine("wav2vec2_onnx")
class Wav2Vec2OnnxEngine(SpeechToTextEngine):
    label: ClassVar[str] = "wav2vec2-onnx"
    worker: ClassVar[str] = "Wav2Vec2PhonemeRecogniser"
    Options = Wav2Vec2OnnxOptions
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "wav2vec2_onnx", download_mib=60,
                             pattern=PlatformPattern("macos", "arm64")),
    )

    def catalog_options(self, variant, mode, weights_dir) -> dict[str, Any]:
        return {"model": weights_dir.name}  # the vocabulary lies above the ONNX file's folder

    def worker_settings(self, model, device) -> dict[str, Any]:
        return {**super().worker_settings(model, device), "g2p": envs.OMNIA_INFER_G2P}
