"""What a managed install may download, each pinned by size and SHA-256: the prebuilt llama.cpp
servers (one release, per OS, architecture and backend), the models, and which model to
recommend in each mode.

    asset.py          PinnedAsset: a URL, a size, a digest
    builds.py         LlamaCppBuilds: the pinned llama.cpp builds
    catalog.py        ModelCatalog: the per-mode rule (fit, viability, the default)
    text_models.py    the pinned GGUF text models
    speech_models.py  the pinned Whisper models
"""

from omnia_infer.managed.pins.asset import PinnedAsset
from omnia_infer.managed.pins.builds import LlamaCppBuild, LlamaCppBuilds
from omnia_infer.managed.pins.catalog import ModeBudget, ModeFit, ModelCatalog, ModelPin

__all__ = ["LlamaCppBuild", "LlamaCppBuilds", "ModeBudget", "ModeFit", "ModelCatalog",
           "ModelPin", "PinnedAsset"]
