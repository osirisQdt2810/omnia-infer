"""A managed install: one home folder holding a config, pinned llama.cpp builds and pinned
models, set up and served on the user's behalf (by Omnia, say).

    home.py          ManagedHome: the home folder's layout
    capabilities.py  Capabilities: the report of what this machine can run, each mode and model
    selection_report.py  SelectionReport: what is served, each model with its mode, and where
                     it runs
    modes/           ModeSupport, HostMemory: whether each mode runs here, and its memory
    llama_server/    LlamaServers: the llama-server each backend runs on, and whether it can here
    init/            ManagedInit: the home's config.toml, from a packaged preset
    pins/            what may be downloaded: the llama.cpp builds and the models
    fetching/        getting them onto disk: verified, unpacked safely, installed whole
"""

from omnia_infer.managed.capabilities import Capabilities, ModeRefused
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
from omnia_infer.managed.init import ManagedInit, Selection
from omnia_infer.managed.llama_server import (
    EngineUnusable,
    LlamaServerCheck,
    LlamaServerChoice,
    LlamaServers,
    LocalLlamaServer,
)
from omnia_infer.managed.modes import HostMemory, ModeSupport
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
from omnia_infer.managed.selection_report import SelectionReport

__all__ = ["Archive", "Capabilities", "CudaLibs", "CudaLibsPins", "DiskFull", "DiskSpace",
           "EngineUnusable", "FetchError", "HostMemory", "Installer", "JsonLines",
           "LlamaCppBuild", "LlamaCppBuilds", "LlamaServerCheck", "LlamaServerChoice",
           "LlamaServers", "LocalLlamaServer", "ManagedHome", "ManagedInit", "ModeBudget",
           "ModeFit", "ModeRefused", "ModeSupport", "ModelCatalog", "ModelPin", "PinnedAsset",
           "PinnedFetch", "Selection", "SelectionReport", "UnsafeArchive"]
