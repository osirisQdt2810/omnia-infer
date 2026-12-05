"""llama.cpp's ``llama-server``: GGUF models on CPU, Metal, CUDA, ROCm or Vulkan — the portable
engine.

Needs the ``llama-server`` binary (a llama.cpp release, or ``brew install llama.cpp``).
"""

from __future__ import annotations

import dataclasses

from omnia_infer.devices import Device
from omnia_infer.engines.base import ProcessEngine, prepend_library_path
from omnia_infer.engines.registry import register_engine


@dataclasses.dataclass(frozen=True)
class LlamaCppOptions:
    #: A local .gguf path, or — with ``hf_repo`` — the file name inside that repo.
    model: str = ""
    #: e.g. "Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M" — downloaded by llama-server itself.
    hf_repo: str = ""
    binary: str = "llama-server"
    ctx_size: int = 4096
    #: Layers offloaded to the GPU (0 on CPU; a large number offloads everything).
    gpu_layers: int = 0
    extra_args: tuple[str, ...] = ()
    #: Folders of runtime libraries the server loads that are not beside it (a managed Linux
    #: CUDA build's runtime): put first on its library path.
    library_path: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not (self.model or self.hf_repo):
            raise ValueError('no model to serve: set hf_repo = "<repo>:<quantization>", or '
                             'model = "<path to a .gguf file>"')


@register_engine("llamacpp")
class LlamaCppEngine(ProcessEngine):
    Options = LlamaCppOptions
    backends = ("cpu", "apple", "nvidia", "rocm", "vulkan")

    def command(self, device: Device) -> list[str]:
        o = self.options
        if o.hf_repo:
            # ``model`` then names a file in the repo (-hff); left out, llama-server takes the
            # file the repo's quantization tag names.
            source = ["-hf", o.hf_repo, *(["-hff", o.model] if o.model else [])]
        else:
            source = ["-m", o.model]
        return [
            o.binary, *source, "--host", "127.0.0.1", "--port", str(self.spec.port),
            "--alias", self.id, "-c", str(o.ctx_size),
            "-ngl", str(0 if device.backend == "cpu" else o.gpu_layers),
            *o.extra_args,
        ]

    def environment(self, device: Device) -> dict[str, str]:
        env = super().environment(device)
        # ``-hf`` downloads into llama.cpp's own cache, not Hugging Face's.
        env["LLAMA_CACHE"] = str(self.paths.llama_cache)
        return prepend_library_path(env, self.options.library_path)
