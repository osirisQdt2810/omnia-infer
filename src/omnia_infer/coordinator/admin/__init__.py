"""The server's own resources: what this machine can run, and what it is running.

    control.py   ControlService: status, warm, stop (per device)
    engines.py   EngineService: engines' support + install records; env_state() (a model's env IS
                 its engine's), remove_env() for every model on it
    library.py   ModelLibraryService, CatalogLookup, EngineInstallation: catalog x mode ->
                 support/env/weights/disk/loaded; prepare/fetch/remove -> Job
    machine.py   MachineService: MachineReport, cached for 30 s, off the loop
    nodes.py     NodeService: a cluster's other machines (GET /admin/nodes)
    settings.py  SettingsService: idle timeouts, queue policy
    tenants.py   Who shares the server, and what each one used.
    api/         ``/admin``, the server's own resources, one router per resource (§2.8).
    jobs/        The page about long tasks, which run in the background.
"""

from omnia_infer.coordinator.admin.control.service import ControlService
from omnia_infer.coordinator.admin.engines.service import EngineService
from omnia_infer.coordinator.admin.machine.service import MachineService
from omnia_infer.coordinator.admin.models.service import (
    CatalogLookup,
    EngineInstallation,
    ModelLibraryService,
)
from omnia_infer.coordinator.admin.nodes.service import NodeService
from omnia_infer.coordinator.admin.settings.service import SettingsService

__all__ = ["CatalogLookup", "ControlService", "EngineInstallation", "EngineService",
           "MachineService", "ModelLibraryService", "NodeService", "SettingsService"]
