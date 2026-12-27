"""``faster_whisper``: what the gateway knows of it. On a GPU it runs on CUDA only (§2.4), where it
needs cuBLAS 12, which llama.cpp's CUDA build needs too and which is fetched once for both."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.pins import GPU_LIBS
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.builds.requirements import (
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)
from omnia_infer.engines.stt.backends.faster_whisper.options import FasterWhisperOptions
from omnia_infer.engines.stt.base import SpeechToTextEngine

if TYPE_CHECKING:
    from omnia_infer.core.devices.compatibility.environment import Environment

# cuBLAS 12.8: CTranslate2 needs only this of CUDA (no cuDNN).
_CUBLAS = {("linux", "x86_64"): GPU_LIBS["cublas-linux-x86_64"],
           ("windows", "x86_64"): GPU_LIBS["cublas-windows-x86_64"]}


def _gpu_plan(env: "Environment") -> InstallPlan:
    os_, arch = env.platform.os, env.platform.arch
    lock = PipLockRequirement("faster_whisper", os_, arch, "cuda", download_mib=60)
    libs = (_CUBLAS[os_, arch],) if (os_, arch) in _CUBLAS else ()
    return InstallPlan((PythonRequirement((3, 13), (3, 14)), lock, *libs))


@register_engine("faster_whisper")
class FasterWhisperEngine(SpeechToTextEngine):
    label: ClassVar[str] = "faster-whisper"
    worker: ClassVar[str] = "FasterWhisperRecogniser"
    Options = FasterWhisperOptions
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "faster_whisper", download_mib=60),
        PlatformBuild(Mode.GPU, _gpu_plan, PlatformPattern(accelerator="cuda")),
    )

    def worker_settings(self, model, device) -> dict[str, Any]:
        cuda, compute = device.backend == "nvidia", self.check_options(model).compute_type
        if compute == "auto":
            compute = "float16" if cuda else "int8"
        return {**super().worker_settings(model, device), "device": "cuda" if cuda else "cpu",
                "compute_type": compute}
