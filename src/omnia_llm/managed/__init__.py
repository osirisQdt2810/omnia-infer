"""A managed install: one home folder holding a config, pinned llama.cpp builds and pinned
models, set up and served on the user's behalf (by Omnia, say).

    builds.py        the pinned llama.cpp builds, per OS, architecture and backend
    catalog.py       the pinned models, and which to recommend for a machine
    home.py          the home folder's layout
    capabilities.py  what this machine can run: each mode, and the models for it
    fetch.py         downloading a pinned file, verified, atomically; JSON-line progress
    unpack.py        unpacking an archive that may not write outside its folder
    install.py       a pinned build or model, into the home
    init.py          the home's config.toml, from a packaged preset (omnia_llm/presets/)
"""

from omnia_llm.managed.builds import LlamaCppBuild, LlamaCppBuilds, PinnedAsset
from omnia_llm.managed.capabilities import Capabilities
from omnia_llm.managed.catalog import ModelCatalog, ModelPin
from omnia_llm.managed.fetch import FetchError, JsonLines, PinnedFetch
from omnia_llm.managed.home import ManagedHome
from omnia_llm.managed.init import ManagedInit
from omnia_llm.managed.install import Installer
from omnia_llm.managed.unpack import UnsafeArchive

__all__ = ["Capabilities", "FetchError", "Installer", "JsonLines", "LlamaCppBuild",
           "LlamaCppBuilds", "ManagedHome", "ManagedInit", "ModelCatalog", "ModelPin",
           "PinnedAsset", "PinnedFetch", "UnsafeArchive"]
