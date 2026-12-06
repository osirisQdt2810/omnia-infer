"""The server's own resources: what this machine can run, and what it is running.

    machine_service.py    MachineService: MachineReport, cached for 30 s, off the loop
    library_service.py    ModelLibraryService: catalog x mode -> support/env/weights/disk;
                          prepare/remove -> Job
    engine_service.py     EngineService: engines' support + install records (read-only);
                          prune() removes an unused engine env
    selection_service.py  SelectionService: prepared choices -> fetch weights, serve, load
    settings_service.py   SettingsService: idle timeouts, queue policy
    control_service.py    ControlService: status, warm, stop (per device)

A known simplification (noted for follow-up, not hidden): the catalog-to-engine ``options``
wiring — which file path or repo id an engine's ``model`` option receives once
``FetchWeightsStep`` has fetched it — is not resolved per engine here; ``SelectionService``
passes the model's own catalog id. Finishing that wiring is required before a selection serves
real traffic end to end; every other seam (validation, jobs, the API) is real.
"""

from omnia_infer.services.admin.control_service import ControlService
from omnia_infer.services.admin.engine_service import EngineService
from omnia_infer.services.admin.library_service import ModelLibraryService
from omnia_infer.services.admin.machine_service import MachineService
from omnia_infer.services.admin.selection_service import PendingRegistration, SelectionService
from omnia_infer.services.admin.settings_service import SettingsService

__all__ = ["ControlService", "EngineService", "MachineService", "ModelLibraryService",
           "PendingRegistration", "SelectionService", "SettingsService"]
