"""``/admin``, the server's own resources, one router per resource (§2.8).

    machine_router.py    MachineRouter       GET /admin/machine
    library_router.py    ModelLibraryRouter  GET /admin/models[/{id}], POST .../prepare,
                                             DELETE /admin/models/{id}
    engines_router.py    EnginesRouter       GET /admin/engines (read-only diagnostics)
    selection_router.py  SelectionRouter     GET/PUT /admin/selection (fetches weights)
    jobs_router.py       JobsRouter          GET /admin/jobs, /admin/jobs/{id}, DELETE
    settings_router.py   SettingsRouter      GET/PUT /admin/settings
    control_router.py    ControlRouter       GET /admin/status, POST /admin/warm, /stop
"""

from omnia_infer.api.admin.control_router import ControlRouter
from omnia_infer.api.admin.engines_router import EnginesRouter
from omnia_infer.api.admin.jobs_router import JobsRouter
from omnia_infer.api.admin.library_router import ModelLibraryRouter
from omnia_infer.api.admin.machine_router import MachineRouter
from omnia_infer.api.admin.selection_router import SelectionRouter
from omnia_infer.api.admin.settings_router import SettingsRouter

__all__ = ["ControlRouter", "EnginesRouter", "JobsRouter", "MachineRouter",
           "ModelLibraryRouter", "SelectionRouter", "SettingsRouter"]
