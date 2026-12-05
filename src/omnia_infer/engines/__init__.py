"""Engines: the abstraction, and the engines that run on more than one platform.

    vllm            text   NVIDIA (CUDA), AMD (ROCm build of vLLM)
    diffusers       image  NVIDIA, AMD, Apple (MPS), CPU
    llamacpp        text   every platform (GGUF; llama.cpp's own server)
    faster_whisper  stt    every platform; the GPU through CUDA, the CPU elsewhere

An engine that runs on ONE platform only lives with that platform, in
``omnia_infer.platforms.<platform>`` (MLX, under ``apple``). Either way it registers by name with
``@register_engine`` and says where it runs in ``backends``.
"""

from omnia_infer.engines.base import Engine, EngineBusy, ProcessEngine
from omnia_infer.engines.registry import ENGINES, register_engine

# isort: split
# The portable engines register themselves on import, after the names they subclass exist.
from omnia_infer.engines import (  # noqa: E402, F401 - registration
    diffusers,
    faster_whisper,
    llamacpp,
    vllm,
)

__all__ = ["ENGINES", "Engine", "EngineBusy", "ProcessEngine", "register_engine"]
