"""What a managed install may download, each pinned by size and SHA-256: the prebuilt llama.cpp
servers (one release, per OS, architecture and backend), the models, and which model to
recommend in each mode.

    asset.py          PinnedAsset: a URL, a size, a digest
    builds.py         LlamaCppBuilds: the pinned llama.cpp builds
    catalog.py        ModelCatalog: the per-mode rule (fit, viability, the default)
    text_models.py    the pinned GGUF text models
    speech_models.py  the pinned Whisper models
    gpu_libs.py       CudaLibsPins: the CUDA libraries speech recognition loads on NVIDIA
"""

from omnia_infer.managed.pins.asset import PinnedAsset
from omnia_infer.managed.pins.builds import LlamaCppBuild, LlamaCppBuilds
from omnia_infer.managed.pins.catalog import ModeBudget, ModeFit, ModelCatalog, ModelPin
from omnia_infer.managed.pins.gpu_libs import CudaLibs, CudaLibsPins

__all__ = ["CudaLibs", "CudaLibsPins", "LlamaCppBuild", "LlamaCppBuilds", "ModeBudget",
           "ModeFit", "ModelCatalog", "ModelPin", "PinnedAsset"]
