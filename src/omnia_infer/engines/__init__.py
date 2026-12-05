"""Engines: how a model is served.

    engine.py    Engine: the interface the gateway talks to; EngineBusy
    options.py   EngineOptions: a model's ``[models.options]`` read into its engine's ``Options``
    registry.py  ENGINES and ``@register_engine``: ``[[models]] engine = "<name>"``
    process/     ProcessEngine: a model as a child process on a loopback port, and its parts
    backends/    the engines that run on more than one platform:

    vllm            text   NVIDIA (CUDA), AMD (ROCm build of vLLM)
    diffusers       image  NVIDIA, AMD, Apple (MPS), CPU
    llamacpp        text   every platform (GGUF; llama.cpp's own server)
    faster_whisper  stt    every platform; the GPU through CUDA, the CPU elsewhere

An engine that runs on ONE platform only lives with that platform, in
``omnia_infer.platforms.<platform>`` (MLX, under ``apple``). Either way it registers by name with
``@register_engine`` and says where it runs in ``backends``.
"""

from omnia_infer.engines.engine import Engine, EngineBusy
from omnia_infer.engines.options import EngineOptions, NoOptions
from omnia_infer.engines.registry import ENGINES, register_engine

# isort: split
from omnia_infer.engines.process import ProcessEngine

# isort: split
# The portable engines register themselves on import, after the names they subclass exist.
from omnia_infer.engines import backends  # noqa: E402, F401 - registration

__all__ = ["ENGINES", "Engine", "EngineBusy", "EngineOptions", "NoOptions", "ProcessEngine",
           "register_engine"]
