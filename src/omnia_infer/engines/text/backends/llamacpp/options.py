"""What a llama.cpp model may set."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class LlamaCppOptions:
    #: A local .gguf path, or — with ``hf_repo`` — the file name inside that repo.
    model: str = ""
    #: e.g. "Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M" — downloaded by llama-server itself.
    hf_repo: str = ""
    #: A ``llama-server`` for this model alone; "" for the environment's.
    binary: str = ""
    ctx_size: int = 4096
    #: Layers offloaded to the GPU (0 on CPU; a large number offloads everything, as a catalog
    #: model's are).
    gpu_layers: int = 0
    #: How many layers the model has (the catalog's, for a GGUF it pins): with it known, part of
    #: them may stay in system RAM on a GPU a little too small for all (``offloaded``).
    layers: int = 0
    extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not (self.model or self.hf_repo):
            raise ValueError('no model to serve: set hf_repo = "<repo>:<quantization>", or '
                             'model = "<path to a .gguf file>"')
