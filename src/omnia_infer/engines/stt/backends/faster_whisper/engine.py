"""``faster_whisper``: what the gateway knows of it. On a GPU it runs on CUDA only (§2.4), where
CTranslate2 needs cuBLAS 12 and nothing else of CUDA (no cuDNN)."""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import CUBLAS, PlatformBuild
from omnia_infer.engines.stt.backends.faster_whisper.options import FasterWhisperOptions
from omnia_infer.engines.stt.base import SpeechToTextEngine


@register_engine("faster_whisper")
class FasterWhisperEngine(SpeechToTextEngine):
    label: ClassVar[str] = "faster-whisper"
    worker: ClassVar[str] = "FasterWhisperRecogniser"
    Options = FasterWhisperOptions
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "faster_whisper", download_mib=60),
        PlatformBuild.locked(Mode.GPU, "faster_whisper", accelerator="cuda", download_mib=60,
                             pattern=PlatformPattern(accelerator="cuda"), gpu_libs=CUBLAS),
    )

    def worker_settings(self, model, device) -> dict[str, Any]:
        cuda, compute = device.backend == "nvidia", self.check_options(model).compute_type
        if compute == "auto":
            compute = "float16" if cuda else "int8"
        return {**super().worker_settings(model, device), "device": "cuda" if cuda else "cpu",
                "compute_type": compute}
