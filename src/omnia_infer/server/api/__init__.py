"""Layer 5: HTTP only — one error model, one access guard, one router per resource (§2.8).
Reaches the inference layers only through ``server.services`` (``TYPE_CHECKING`` annotations
aside).

    app.py           ApiApp: the FastAPI app — every router, the error model, the access guard
    dependencies.py  ApiDependencies: a request's token/scope, resolved once per route
    policy/          who may call what, and how a refusal looks
    routes/          the routers: openai/ (``/v1``) and admin/ (``/admin``)
"""

from omnia_infer.server.api.app import ApiApp
from omnia_infer.server.api.dependencies import ApiDependencies

__all__ = ["ApiApp", "ApiDependencies"]
