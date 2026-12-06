"""Mechanics for binary (non-pip) requirements: unpacking, checking an operator's own binary.

    llamacpp_builds.py     LlamaCppBuilds: unpack a fetched llama.cpp release, find its binary
    cuda_libs.py            CudaLibsPins: unpack the shared CUDA runtime's wheel
    llama_server_check.py   LlamaServerCheck: an operator's own llama-server, inspected/verified
    python_builds.py        StandalonePythonPins: a pinned python-build-standalone CPython
"""

from omnia_infer.install.binaries.cuda_libs import CudaLibsPins
from omnia_infer.install.binaries.llama_server_check import (
    EngineUnusable,
    LlamaServerCheck,
    LocalLlamaServer,
)
from omnia_infer.install.binaries.llamacpp_builds import LlamaCppBuilds
from omnia_infer.install.binaries.python_builds import StandalonePythonPins

__all__ = ["CudaLibsPins", "EngineUnusable", "LlamaCppBuilds", "LlamaServerCheck",
           "LocalLlamaServer", "StandalonePythonPins"]
