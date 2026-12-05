"""A managed install: one home folder holding a config, pinned llama.cpp builds and pinned
models, set up and served on the user's behalf (by Omnia, say).

    home.py          ManagedHome: the home folder's layout
    capabilities.py  Capabilities: what this machine can run, each mode and its models
    init.py          ManagedInit: the home's config.toml, from a packaged preset
    pins/            what may be downloaded: the llama.cpp builds and the models
    fetching/        getting them onto disk: verified, unpacked safely, installed whole
"""

from omnia_infer.managed.capabilities import Capabilities
from omnia_infer.managed.fetching import (
    Archive,
    DiskFull,
    DiskSpace,
    FetchError,
    Installer,
    JsonLines,
    PinnedFetch,
    UnsafeArchive,
)
from omnia_infer.managed.home import ManagedHome
from omnia_infer.managed.init import ManagedInit
from omnia_infer.managed.pins import (
    CudaLibs,
    CudaLibsPins,
    LlamaCppBuild,
    LlamaCppBuilds,
    ModeBudget,
    ModeFit,
    ModelCatalog,
    ModelPin,
    PinnedAsset,
)

__all__ = ["Archive", "Capabilities", "CudaLibs", "CudaLibsPins", "DiskFull", "DiskSpace", "FetchError", "Installer",
           "JsonLines", "LlamaCppBuild", "LlamaCppBuilds", "ManagedHome", "ManagedInit",
           "ModeBudget", "ModeFit", "ModelCatalog", "ModelPin", "PinnedAsset", "PinnedFetch",
           "UnsafeArchive"]
