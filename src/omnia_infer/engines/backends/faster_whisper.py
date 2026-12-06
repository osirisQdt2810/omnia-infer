"""faster-whisper: speech recognition (Whisper on CTranslate2), served by our own worker in the
OpenAI ``/v1/audio/transcriptions`` shape, with word timings and probabilities.

Runs on the GPU only through CUDA, where it needs cuBLAS 12 (the managed home's ``cuda_libs``
folder, or the system's). Everywhere else, Apple Silicon, ROCm and Vulkan machines included, it
runs on the CPU with int8 weights: CTranslate2 has no Metal, ROCm or Vulkan build. There it
takes none of the GPU's memory (:meth:`FasterWhisperEngine.device_need`), so a text model on the
GPU never waits for it.

Needs the ``stt`` extra (``pip install 'omnia-infer[stt]'``) and the model's files: a folder
``omnia-infer models fetch whisper-<size>`` fills.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from omnia_infer.config import ConfigError, ModelSpec
from omnia_infer.devices import Device
from omnia_infer.engines.process import LibraryPath, ProcessEngine
from omnia_infer.engines.registry import register_engine

#: What CTranslate2 takes for ``compute_type``, and ``auto`` (float16 on CUDA, int8 on a CPU).
COMPUTE_TYPES = ("auto", "int8", "int8_float16", "int8_float32", "int8_bfloat16", "float16",
                 "bfloat16", "float32", "default")
#: The files a converted Whisper model cannot run without.
_MODEL_FILES = ("model.bin", "config.json")


@dataclasses.dataclass(frozen=True)
class FasterWhisperOptions:
    #: The model's folder; or a pinned id (``whisper-small.en``), found under the model cache.
    model: str
    #: ``auto``: float16 on CUDA, int8 on a CPU. ``int8_float16`` halves a large model's VRAM.
    compute_type: str = "auto"
    #: A folder of cuBLAS libraries to load on CUDA (a managed home's); "" for the system's.
    cuda_libs: str = ""
    #: CPU threads on a CPU; 0 lets CTranslate2 choose.
    cpu_threads: int = 0
    beam_size: int = 5

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>" or a pinned id such as '
                             '"whisper-small.en"')
        if self.compute_type not in COMPUTE_TYPES:
            raise ValueError(f"compute_type must be one of {', '.join(COMPUTE_TYPES)}, not "
                             f"{self.compute_type!r}")
        if self.cpu_threads < 0 or self.beam_size < 1:
            raise ValueError("cpu_threads must be 0 or more and beam_size 1 or more")


@register_engine("faster_whisper")
class FasterWhisperEngine(ProcessEngine):
    Options = FasterWhisperOptions
    backends = ("cpu", "nvidia", "apple", "rocm", "vulkan")
    #: Probes whose devices it never computes on: it runs on the CPU there.
    cpu_only_on = ("rocm", "vulkan")

    def on_cuda(self, device: Device) -> bool:
        return device.backend == "nvidia"

    def command(self, device: Device) -> list[str]:
        o = self.options
        cuda = self.on_cuda(device)
        compute = o.compute_type
        if compute == "auto" or (not cuda and "float16" in compute):
            compute = "float16" if cuda else "int8"
        args = ["--model-dir", str(self.model_dir()), "--model-id", self.id,
                "--device", "cuda" if cuda else "cpu", "--compute-type", compute,
                "--host", "127.0.0.1", "--port", str(self.spec.port),
                "--cpu-threads", str(o.cpu_threads), "--beam-size", str(o.beam_size)]
        if cuda and o.cuda_libs:
            args += ["--dll-dir", o.cuda_libs]
        return self.titled("speech-engine", "omnia_infer.workers.whisper_server", *args)

    def environment(self, device: Device) -> dict[str, str]:
        env = super().environment(device)
        if self.on_cuda(device) and self.options.cuda_libs:
            env = LibraryPath.prepend(env, [self.options.cuda_libs])
        return env

    def computes_on_device(self) -> bool:
        """Not where it runs on the CPU beside a GPU it cannot use."""
        return type(self.probe).registry_name not in self.cpu_only_on

    @classmethod
    def computes_on_gpu(cls, backend: str) -> bool:
        """Only through CUDA: on Apple's unified memory it is placed on the Mac's one device,
        and still computes on its CPU."""
        return backend == "nvidia"

    def device_need(self, profile: ModelSpec) -> int:
        """None of the device's memory where it runs on the CPU beside a GPU it cannot use."""
        return profile.required_mib if self.computes_on_device() else 0

    def model_dir(self) -> Path:
        """The model's folder.

        Raises:
            ConfigError: it is not there, naming the command that fetches it.
        """
        given = Path(self.options.model).expanduser()
        folder = given if given.is_absolute() else self.paths.model_cache / "whisper" / given
        if not all((folder / name).is_file() for name in _MODEL_FILES):
            name = given.name if given.name.startswith("whisper-") else self.id
            raise ConfigError(f"model {self.id!r}: no Whisper model at {folder}; run "
                              f"`omnia-infer models fetch {name}` first")
        return folder
