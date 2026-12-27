"""faster-whisper: Whisper on CTranslate2, served by ``python -m omnia_infer.engines.stt.worker
--engine faster_whisper``.

CPU everywhere; **CUDA only** on a GPU (§2.4) — in 0.5 a non-CUDA GPU mode ran it on the CPU
anyway; in 0.6 that mode simply has no build (hidden). Needs cuBLAS 12 on CUDA
(``GpuLibsRequirement``, shared with llama.cpp's CUDA build, §2.4 "Download economy").

Holds: ``FasterWhisperOptions``, ``FasterWhisperEngine``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.pins import GPU_LIBS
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

#: What CTranslate2 takes for ``compute_type``; ``auto`` picks float16 on CUDA, int8 on a CPU.
COMPUTE_TYPES = ("auto", "int8", "int8_float16", "int8_float32", "int8_bfloat16", "float16",
                "bfloat16", "float32", "default")

#: faster_whisper's checked-in locks (CPU and CUDA, every platform) are all resolved for
#: exactly this interpreter (``uv pip compile --python-version 3.13``): a gateway running any
#: other Python must get a provisioned 3.13 instead of handing its own interpreter to pip.
_PYTHON_RANGE = PythonRequirement((3, 13), (3, 14))

# cuBLAS 12.8: CTranslate2 needs only this of CUDA (no cuDNN), same pin as llama.cpp's build
# (generated from the manifest, D39).
_CUBLAS = {("linux", "x86_64"): GPU_LIBS["cublas-linux-x86_64"],
           ("windows", "x86_64"): GPU_LIBS["cublas-windows-x86_64"]}


def _cpu_plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "faster_whisper", env.platform.os, env.platform.arch, "cpu", download_mib=60)))


def _gpu_plan(env: "Environment") -> InstallPlan:
    key = (env.platform.os, env.platform.arch)
    steps = [_PYTHON_RANGE, PipLockRequirement("faster_whisper", env.platform.os,
                                               env.platform.arch, "cuda", download_mib=60)]
    if key in _CUBLAS:
        steps.append(_CUBLAS[key])
    return InstallPlan(tuple(steps))


@dataclasses.dataclass(frozen=True)
class FasterWhisperOptions:
    #: The model's folder name under the model cache, or an absolute path.
    model: str
    compute_type: str = "auto"
    cpu_threads: int = 0
    beam_size: int = 5
    #: The spoken language, forced (an English-only model whose id has no ``.en``, such as
    #: Distil-Whisper large-v3); "" lets the request say, or the model detect it.
    language: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>"')
        if self.compute_type not in COMPUTE_TYPES:
            raise ValueError(f"compute_type must be one of {', '.join(COMPUTE_TYPES)}, not "
                             f"{self.compute_type!r}")
        if self.cpu_threads < 0 or self.beam_size < 1:
            raise ValueError("cpu_threads must be 0 or more and beam_size 1 or more")


@register_engine("faster_whisper")
class FasterWhisperEngine(SpeechToTextEngine):
    label: ClassVar[str] = "faster-whisper"
    Options = FasterWhisperOptions

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.CPU, _cpu_plan, PlatformPattern.ANY),
        PlatformBuild(Mode.GPU, _gpu_plan, PlatformPattern(accelerator="cuda")),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        cuda = device.backend == "nvidia"
        compute = options.compute_type
        if compute == "auto":
            compute = "float16" if cuda else "int8"
        argv = self._worker_argv(
            model, env, port, self.model_dir(options.model, env),
            "--device", "cuda" if cuda else "cpu", "--compute-type", compute,
            "--cpu-threads", str(options.cpu_threads), "--beam-size", str(options.beam_size),
            *self._language_flag(options.language))
        return WorkerLaunch(argv=argv, library_dirs=env.library_dirs if cuda else ())

    def weights_options(self, weights_dir, variant) -> dict:
        return {"model": weights_dir.name}
