"""What a managed install may download, each pinned by size and SHA-256: the prebuilt llama.cpp
servers (one release, per OS, architecture and backend) and the GGUF models, with which model to
recommend for a machine.

    asset.py    PinnedAsset: a URL, a size, a digest
    builds.py   LlamaCppBuilds: the pinned llama.cpp builds
    catalog.py  ModelCatalog: the pinned models and the per-mode preference
"""

from omnia_infer.managed.pins.asset import PinnedAsset
from omnia_infer.managed.pins.builds import LlamaCppBuild, LlamaCppBuilds
from omnia_infer.managed.pins.catalog import ModelCatalog, ModelPin

__all__ = ["LlamaCppBuild", "LlamaCppBuilds", "ModelCatalog", "ModelPin", "PinnedAsset"]
