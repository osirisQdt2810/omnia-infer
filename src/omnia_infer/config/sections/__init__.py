"""The config file's tables, one typed value object each.

    server.py   ServerConfig: ``[server]``, the gateway's address and timers
    paths.py    PathsConfig: ``[paths]``, the state and model-cache folders
    devices.py  DevicesConfig: ``[devices]``, which probe and how devices are shared
    model.py    ModelSpec: one ``[[models]]`` entry, and its ``when_cpu_busy`` override
    managed.py  ManagedConfig: ``[managed]``, what a managed home chose; ModelChoice
"""

from omnia_infer.config.sections.devices import DevicesConfig
from omnia_infer.config.sections.managed import MODES, ManagedConfig, ModelChoice
from omnia_infer.config.sections.model import KINDS, CpuBusyOverride, ModelSpec
from omnia_infer.config.sections.paths import PathsConfig
from omnia_infer.config.sections.server import ServerConfig

__all__ = ["KINDS", "MODES", "CpuBusyOverride", "DevicesConfig", "ManagedConfig", "ModelChoice",
           "ModelSpec", "PathsConfig", "ServerConfig"]
