"""The server's own resources: what this machine can run, and what it is running.

    control.py             ControlService: status, warm, stop (per device)
    engines.py             EngineService: engines' support + install records; env_state() (a
                           model's env IS its engine's), remove_env() for every model on it
    library.py             ModelLibraryService, CatalogLookup, EngineInstallation: catalog x mode
                           -> support/env/weights/disk/loaded; prepare/fetch/remove -> Job
    machine.py             MachineService: MachineReport, cached for 30 s, off the loop
    nodes.py               NodeService: a cluster's other machines (GET /admin/nodes)
    settings.py            SettingsService: idle timeouts, queue policy
"""

from omnia_infer.server.services.admin.control import ControlService
from omnia_infer.server.services.admin.engines import EngineService
from omnia_infer.server.services.admin.library import (
    CatalogLookup,
    EngineInstallation,
    ModelLibraryService,
)
from omnia_infer.server.services.admin.machine import MachineService
from omnia_infer.server.services.admin.nodes import NodeService
from omnia_infer.server.services.admin.settings import SettingsService

__all__ = ["CatalogLookup", "ControlService", "EngineInstallation", "EngineService",
           "MachineService", "ModelLibraryService", "NodeService", "SettingsService"]
