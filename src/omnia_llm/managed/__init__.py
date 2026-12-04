"""A managed install: one home folder holding a config, pinned llama.cpp builds and pinned
models, set up and served on the user's behalf (by Omnia, say).

    builds.py        the pinned llama.cpp builds, per OS, architecture and backend
    catalog.py       the pinned models, and which to recommend for a machine
    home.py          the home folder's layout
    capabilities.py  what this machine can run: each mode, and the models for it
"""

from omnia_llm.managed.builds import LlamaCppBuild, LlamaCppBuilds, PinnedAsset
from omnia_llm.managed.capabilities import Capabilities
from omnia_llm.managed.catalog import ModelCatalog, ModelPin
from omnia_llm.managed.home import ManagedHome

__all__ = ["Capabilities", "LlamaCppBuild", "LlamaCppBuilds", "ManagedHome", "ModelCatalog",
           "ModelPin", "PinnedAsset"]
