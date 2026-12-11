"""``/admin``, the server's own resources, one router per resource (§2.8).

    machine.py           MachineRouter       GET /admin/machine
    library.py           ModelLibraryRouter  GET /admin/models[/{id}], POST .../prepare,
                                             POST .../fetch, DELETE /admin/models/{id}
    engines.py           EnginesRouter       GET /admin/engines (read-only diagnostics)
    jobs.py              JobsRouter          GET /admin/jobs, /admin/jobs/{id}, DELETE
    settings.py          SettingsRouter      GET/PUT /admin/settings
    control.py           ControlRouter       GET /admin/status, POST /admin/warm, /stop,
                                             GET /admin/routes (admin)
                         NodesRouter         GET /admin/nodes (admin: a cluster's other machines)
    tenants.py           TenantsRouter       GET /admin/tenants[/{name}], PUT, DELETE (admin)
"""

from omnia_infer.server.api.routes.admin.control import ControlRouter, NodesRouter
from omnia_infer.server.api.routes.admin.engines import EnginesRouter
from omnia_infer.server.api.routes.admin.jobs import JobsRouter
from omnia_infer.server.api.routes.admin.library import ModelLibraryRouter
from omnia_infer.server.api.routes.admin.machine import MachineRouter
from omnia_infer.server.api.routes.admin.settings import SettingsRouter
from omnia_infer.server.api.routes.admin.tenants import TenantsRouter

__all__ = ["ControlRouter", "EnginesRouter", "JobsRouter", "MachineRouter",
           "ModelLibraryRouter", "NodesRouter", "SettingsRouter", "TenantsRouter"]
