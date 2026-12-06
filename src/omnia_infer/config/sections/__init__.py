"""The config file's tables, one typed value object each.

    server.py        ServerConfig: ``[server]``, the gateway's address and timers
    paths.py         PathsConfig: ``[paths]``, the state and model-cache folders
    devices.py       DevicesConfig: ``[devices]``, which probe and how devices are shared
    model.py         ModelSpec: a 0.5 hand-config ``[[models]]`` entry (kept, §2.9)
    managed.py       ManagedConfig: 0.5's ``[managed]`` legacy selection (kept, §2.9)
    served_model.py  ServedModel: one model as the 0.6 catalog/serving layer sees it (§2.2)
"""

from omnia_infer.config.sections.devices import DevicesConfig
from omnia_infer.config.sections.managed import MODES, ManagedConfig, ModelChoice
from omnia_infer.config.sections.model import KINDS, CpuBusyOverride, ModelSpec
from omnia_infer.config.sections.paths import PathsConfig
from omnia_infer.config.sections.served_model import ServedModel
from omnia_infer.config.sections.server import ServerConfig

__all__ = ["KINDS", "MODES", "CpuBusyOverride", "DevicesConfig", "ManagedConfig", "ModelChoice",
           "ModelSpec", "PathsConfig", "ServedModel", "ServerConfig"]
