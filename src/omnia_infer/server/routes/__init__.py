"""The gateway's HTTP routes, one router per area; the token is checked before any of them
(:class:`~omnia_infer.server.access.AccessGuard`).

    status_routes.py        StatusRoutes: ``/health`` (no token) and ``/status``
    capabilities_routes.py  CapabilitiesRoutes: ``/capabilities``
    setup_routes.py         SetupRoutes: ``/setup`` and ``/setup/job`` (an admin token to change)
    control_routes.py       ControlRoutes: ``/settings``, ``/warm``, ``/stop``
    json_body.py            JsonBody: a body read as a JSON object
    v1/                     OpenAIRoutes: ``/v1/...``, chat, completions, images and audio
"""

from omnia_infer.server.routes.capabilities_routes import CapabilitiesRoutes
from omnia_infer.server.routes.control_routes import ControlRoutes
from omnia_infer.server.routes.json_body import JsonBody
from omnia_infer.server.routes.setup_routes import SetupRoutes
from omnia_infer.server.routes.status_routes import StatusRoutes
from omnia_infer.server.routes.v1 import OpenAIRoutes

__all__ = ["CapabilitiesRoutes", "ControlRoutes", "JsonBody", "OpenAIRoutes", "SetupRoutes",
           "StatusRoutes"]
