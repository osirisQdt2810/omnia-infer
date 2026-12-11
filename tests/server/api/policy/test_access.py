"""``AccessGuard``: a token must grant the route's permission; ``use`` and ``admin`` are
refused with 0.15's words, a fine-scoped token is told which scope it lacks; the request is
labelled with the token's tenant only under tenancy."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from omnia_infer.core.telemetry import RequestContext
from omnia_infer.server.api.policy import AccessGuard, Lockout
from omnia_infer.server.services.tenancy.tokens import TokenStore

ADMIN_ONLY = ("this token may use the server but not change it; an admin token can "
              "(omnia-infer token issue <name> --admin)")


def _client(tmp_path, *, tenancy: bool = False):
    store = TokenStore(tmp_path / "tokens.json")
    app = FastAPI()
    seen = {}

    async def echo(request: Request) -> dict:
        context = RequestContext.current()
        seen["tenant"] = context.tenant if context is not None else None
        return {"ok": True}

    for method, path in (("POST", "/v1/chat/completions"), ("POST", "/v1/audio/speech"),
                         ("GET", "/admin/nodes"), ("DELETE", "/admin/models/{m}")):
        app.add_api_route(path, echo, methods=[method])
    app.middleware("http")(AccessGuard(store, Lockout(), tenancy=tenancy))

    class _Context:
        """What the telemetry middleware does outermost: a context for each request."""

        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            context, token = RequestContext.begin(None)
            try:
                await self.app(scope, receive, send)
            finally:
                RequestContext.end(token)

    app.add_middleware(_Context)
    return store, TestClient(app), seen


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_use_and_admin_answer_as_in_0_15(tmp_path):
    store, client, _seen = _client(tmp_path)
    use, admin = store.issue("u"), store.issue("a", admin=True)
    assert client.post("/v1/chat/completions", headers=_bearer(use)).status_code == 200
    refused = client.get("/admin/nodes", headers=_bearer(use))
    assert refused.status_code == 403 and refused.json()["error"]["message"] == ADMIN_ONLY
    assert client.delete("/admin/models/x", headers=_bearer(use)).json()["error"][
        "message"] == ADMIN_ONLY
    assert client.get("/admin/nodes", headers=_bearer(admin)).status_code == 200


def test_a_fine_scoped_token_is_told_which_scope_it_lacks(tmp_path):
    store, client, _seen = _client(tmp_path)
    token = store.issue("speaker", scopes=["infer.audio"])
    assert client.post("/v1/audio/speech", headers=_bearer(token)).status_code == 200
    refused = client.post("/v1/chat/completions", headers=_bearer(token))
    assert refused.status_code == 403
    assert refused.json()["error"]["message"] == (
        "this token lacks the infer.text scope (omnia-infer token set speaker --scope "
        "infer.text)")
    assert client.get("/admin/nodes", headers=_bearer(token)).json()["error"][
        "message"] == ADMIN_ONLY


def test_the_tenant_is_assigned_only_under_tenancy(tmp_path):
    store, client, seen = _client(tmp_path)
    token = store.issue("app", tenant="team-a")
    client.post("/v1/chat/completions", headers=_bearer(token))
    assert seen["tenant"] == ""
    store, client, seen = _client(tmp_path / "on", tenancy=True)
    client.post("/v1/chat/completions", headers=_bearer(store.issue("app", tenant="team-a")))
    assert seen["tenant"] == "team-a"
    client.post("/v1/chat/completions", headers=_bearer(store.issue("solo")))
    assert seen["tenant"] == "solo"


def test_a_models_manage_token_passes_the_routes_own_check_too(tmp_path):
    """``ApiDependencies.require`` (defense in depth on prepare, fetch, remove and cancel) asks
    for the route's permission, so a narrow ``models.manage`` token is let through it, and a
    ``use`` token refused with the guard's own words."""
    from omnia_infer.server.api.dependencies import ApiDependencies
    from omnia_infer.server.api.policy.errors import ErrorHandlers
    from omnia_infer.server.services.tenancy.tokens import Permission

    store = TokenStore(tmp_path / "tokens.json")
    app = FastAPI()

    async def remove() -> dict:
        return {"ok": True}

    app.add_api_route("/admin/models/{m}", remove, methods=["DELETE"],
                      dependencies=[ApiDependencies.require(Permission.MODELS_MANAGE)])
    ErrorHandlers.register(app)

    @app.middleware("http")
    async def as_holder(request, call_next):
        request.state.holder = store.verify(request.headers["authorization"].split()[1])
        return await call_next(request)

    client = TestClient(app)
    manager = store.issue("ops", scopes=["models.manage"])
    assert client.delete("/admin/models/x", headers=_bearer(manager)).status_code == 200
    refused = client.delete("/admin/models/x", headers=_bearer(store.issue("u")))
    assert refused.status_code == 403 and refused.json()["error"]["message"] == ADMIN_ONLY
