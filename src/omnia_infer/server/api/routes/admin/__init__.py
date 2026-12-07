"""``/admin``, the server's own resources, one router per resource (§2.8).

    machine.py           MachineRouter       GET /admin/machine
    library.py           ModelLibraryRouter  GET /admin/models[/{id}], POST .../prepare,
                                             DELETE /admin/models/{id}
    engines.py           EnginesRouter       GET /admin/engines (read-only diagnostics)
    selection.py         SelectionRouter     GET/PUT /admin/selection (fetches weights)
    jobs.py              JobsRouter          GET /admin/jobs, /admin/jobs/{id}, DELETE
    settings.py          SettingsRouter      GET/PUT /admin/settings
    control.py           ControlRouter       GET /admin/status, POST /admin/warm, /stop
"""

from omnia_infer.server.api.routes.admin.control import ControlRouter
from omnia_infer.server.api.routes.admin.engines import EnginesRouter
from omnia_infer.server.api.routes.admin.jobs import JobsRouter
from omnia_infer.server.api.routes.admin.library import ModelLibraryRouter
from omnia_infer.server.api.routes.admin.machine import MachineRouter
from omnia_infer.server.api.routes.admin.selection import SelectionRouter
from omnia_infer.server.api.routes.admin.settings import SettingsRouter

__all__ = ["ControlRouter", "EnginesRouter", "JobsRouter", "MachineRouter",
           "ModelLibraryRouter", "SelectionRouter", "SettingsRouter"]
