"""The FastAPI app: one error model, one access guard, one router per resource (§2.8).

    app_factory.py   ApiApp: the FastAPI app — every router, the error model, the access guard
    dependencies.py  ApiDependencies: a request's token/scope, resolved once per route
    error_handlers.py  ErrorHandlers, ErrorResponse: every ``InferFailure`` -> one body shape
    stream_relay.py  StreamRelay: a streamed reply that touches its worker when it ends
    security/        AccessGuard, ScopePolicy, ClientAddress
    openai/          /v1/chat, /completions, /embeddings, /audio, /images, /models
    admin/           /admin/machine, /models, /engines, /selection, /jobs, /settings, /status

``api/legacy/`` (0.5's ``/v1`` aliases and setup-wizard routes) is not part of this PR: every
0.6 client speaks the typed routers above; a 0.5 client upgrading reads the admin API's own
guide. Tracked as follow-up work, same as ``home/migration/``.
"""

from omnia_infer.api.app_factory import ApiApp
from omnia_infer.api.dependencies import ApiDependencies
from omnia_infer.api.error_handlers import ErrorHandlers, ErrorResponse
from omnia_infer.api.stream_relay import StreamRelay

__all__ = ["ApiApp", "ApiDependencies", "ErrorHandlers", "ErrorResponse", "StreamRelay"]
