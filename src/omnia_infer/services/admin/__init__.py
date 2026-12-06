"""The server's own resources: what this machine can run, and what it is running.

    machine_service.py    MachineService: MachineReport, cached for 30 s, off the loop
    library_service.py    ModelLibraryService: catalog x mode -> support/env/weights/disk;
                          prepare/remove -> Job
    library_dependencies.py  CatalogLookup, EngineInstallation: ModelLibraryService's own
                          constructor collaborators, grouped so its signature stays short
    engine_service.py     EngineService: engines' support + install records (read-only);
                          prune() removes an unused engine env
    selection_service.py  SelectionService: validates a choice (offered, prepared, has an
                          engine here) and queues it; how it is SERVED is a
                          ``WorkerPoolBuilder``'s and ``ApplySelectionStep``'s own
    settings_service.py   SettingsService: idle timeouts, queue policy
    control_service.py    ControlService: status, warm, stop (per device)
    restore/              SelectionRestorer: register every served model again after a restart
"""

from omnia_infer.services.admin.control_service import ControlService
from omnia_infer.services.admin.engine_service import EngineService
from omnia_infer.services.admin.library_service import ModelLibraryService
from omnia_infer.services.admin.machine_service import MachineService
from omnia_infer.services.admin.restore import SelectionRestorer
from omnia_infer.services.admin.selection_service import SelectionService
from omnia_infer.services.admin.settings_service import SettingsService

__all__ = ["ControlService", "EngineService", "MachineService", "ModelLibraryService",
           "SelectionRestorer", "SelectionService", "SettingsService"]
