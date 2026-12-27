"""``sherpa_onnx``: what the gateway knows of it: int8 ONNX speech models on a processor (1.2, D45),
Parakeet TDT and Moonshine. On a Mac only so far; Windows and Linux have wheels and wait for a
bench."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.stt.backends.sherpa_onnx.options import SherpaOnnxOptions
from omnia_infer.engines.stt.base import SpeechToTextEngine


@register_engine("sherpa_onnx")
class SherpaOnnxEngine(SpeechToTextEngine):
    label: ClassVar[str] = "sherpa-onnx"
    worker: ClassVar[str] = "SherpaOnnxRecogniser"
    Options = SherpaOnnxOptions
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "sherpa_onnx", download_mib=50,
                             pattern=PlatformPattern("macos", "arm64")),
    )
