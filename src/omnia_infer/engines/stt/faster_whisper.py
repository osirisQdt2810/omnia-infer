"""faster-whisper: Whisper on CTranslate2, served by ``workers.stt.whisper_main``.

CPU everywhere; **CUDA only** on a GPU (§2.4) — in 0.5 a non-CUDA GPU mode ran it on the CPU
anyway; in 0.6 that mode simply has no build (hidden), and a 0.5 selection of it migrates to
CPU (§2.9). Needs cuBLAS 12 on CUDA (``GpuLibsRequirement``, shared with llama.cpp's CUDA build,
§2.4 "Download economy").
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

from omnia_infer_client.schemas.common import Mode

from omnia_infer.engines.platform_build import PlatformBuild
from omnia_infer.engines.registry import register_engine
from omnia_infer.engines.requirements import (
    GpuLibsRequirement,
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)
from omnia_infer.engines.stt.base import SpeechToTextEngine
from omnia_infer.engines.worker_launch import WorkerLaunch
from omnia_infer.environment import PlatformPattern

if TYPE_CHECKING:
    from omnia_infer.config.sections.served_model import ServedModel
    from omnia_infer.devices import Device
    from omnia_infer.environment import Environment
    from omnia_infer.install.env.engine_env import EngineEnv

#: What CTranslate2 takes for ``compute_type``; ``auto`` picks float16 on CUDA, int8 on a CPU.
COMPUTE_TYPES = ("auto", "int8", "int8_float16", "int8_float32", "int8_bfloat16", "float16",
                "bfloat16", "float32", "default")

#: faster_whisper's checked-in locks (CPU and CUDA, every platform) are all resolved for
#: exactly this interpreter (``uv pip compile --python-version 3.13``): a gateway running any
#: other Python must get a provisioned 3.13 instead of handing its own interpreter to pip.
_PYTHON_RANGE = PythonRequirement((3, 13), (3, 14))

# cuBLAS 12.8: CTranslate2 needs only this of CUDA (no cuDNN), same pin as llama.cpp's build.
_CUBLAS = {
    ("linux", "x86_64"): GpuLibsRequirement(
        "12.8",
        "https://files.pythonhosted.org/packages/dc/61/e24b560ab2e2eaeb3c839129175fb330dfcfc29e"
        "5203196e5541a4c44682/nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl",
        "8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142", 567),
    ("windows", "x86_64"): GpuLibsRequirement(
        "12.8",
        "https://files.pythonhosted.org/packages/70/61/7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd5"
        "8f817f3d0f642df20c3/nvidia_cublas_cu12-12.8.4.1-py3-none-win_amd64.whl",
        "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af", 541),
}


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
        from pathlib import Path

        given = Path(options.model).expanduser()
        # "stt": the same kind-named folder every other engine's own cache sits under
        # (env.model_cache / <kind> / ...), and ``HomeLayout.model_dir("stt", id)`` fetches into.
        model_dir = given if given.is_absolute() else env.model_cache / "stt" / given
        argv = (str(env.python), "-m", "omnia_infer.workers.stt.whisper_main", "--model-dir",
               str(model_dir), "--model-id", model.id, "--device", "cuda" if cuda else "cpu",
               "--compute-type", compute, "--host", "127.0.0.1", "--port", str(port),
               "--cpu-threads", str(options.cpu_threads), "--beam-size", str(options.beam_size))
        return WorkerLaunch(argv=argv, library_dirs=env.library_dirs if cuda else ())

    def weights_options(self, weights_dir, variant) -> dict:
        return {"model": weights_dir.name}
