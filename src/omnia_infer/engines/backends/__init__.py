"""The engines that run on more than one platform; each registers itself on import.

    vllm.py            vllm            text   NVIDIA (CUDA), AMD (ROCm build of vLLM)
    diffusers.py       diffusers       image  NVIDIA, AMD, Apple (MPS), CPU
    llamacpp.py        llamacpp        text   every platform (GGUF; llama.cpp's own server)
    faster_whisper.py  faster_whisper  stt    every platform; the GPU through CUDA, else the CPU
"""

from omnia_infer.engines.backends.diffusers import DiffusersEngine
from omnia_infer.engines.backends.faster_whisper import FasterWhisperEngine
from omnia_infer.engines.backends.llamacpp import LlamaCppEngine
from omnia_infer.engines.backends.vllm import VllmEngine

__all__ = ["DiffusersEngine", "FasterWhisperEngine", "LlamaCppEngine", "VllmEngine"]
