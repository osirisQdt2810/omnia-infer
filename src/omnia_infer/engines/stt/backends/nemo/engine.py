"""``nemo``: what the gateway knows of it: NVIDIA's own speech models on a CUDA GPU (1.5, D50),
above all Nemotron Speech Streaming, which transcribes live as well as whole files. On Linux x86_64
only, NeMo's own platform."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.stt.backends.nemo.options import NemoOptions
from omnia_infer.engines.stt.base import SpeechToTextEngine


@register_engine("nemo")
class NemoEngine(SpeechToTextEngine):
    label: ClassVar[str] = "NeMo"
    worker: ClassVar[str] = "NemoRecogniser"
    Options = NemoOptions
    knows_the_hub: ClassVar[bool] = True
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.GPU, "nemo", accelerator="cuda", python=((3, 12), (3, 13)),
                             download_mib=3600,
                             pattern=PlatformPattern("linux", "x86_64", "cuda")),
    )
