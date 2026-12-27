"""``AccessGuard``: a token must grant the route's permission; ``use`` and ``admin`` are
refused with 0.15's words, a fine-scoped token is told which scope it lacks; the request is
labelled with the token's tenant only under tenancy. ``SocketGuard`` (1.5): the same checks on
a WebSocket's handshake, a refusal answered with its status and error body."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, Request, WebSocket
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse

from omnia_infer.core.home.tokens import TokenStore
from omnia_infer.core.telemetry import RequestContext
from omnia_infer.gateway.api.app import permissions
from omnia_infer.gateway.api.policy import AccessGuard, Lockout, SocketGuard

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
    app.middleware("http")(AccessGuard(store, Lockout(), permissions(), tenancy=tenancy))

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
    """``require`` (defense in depth on prepare, fetch, remove and cancel) asks
    for the route's permission, so a narrow ``models.manage`` token is let through it, and a
    ``use`` token refused with the guard's own words."""
    from omnia_infer.coordinator.admin.permission import require
    from omnia_infer.core.home.tokens import Permission
    from omnia_infer.gateway.api.policy.errors import ErrorHandlers

    store = TokenStore(tmp_path / "tokens.json")
    app = FastAPI()

    async def remove() -> dict:
        return {"ok": True}

    app.add_api_route("/admin/models/{m}", remove, methods=["DELETE"],
                      dependencies=[require(Permission.MODELS_MANAGE)])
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


def _socket_client(tmp_path, *, tenancy: bool = False):
    store = TokenStore(tmp_path / "tokens.json")
    lockout = Lockout()
    app = FastAPI()
    seen = {}

    async def stream(websocket: WebSocket) -> None:
        context = RequestContext.current()
        seen["tenant"] = context.tenant if context is not None else None
        await websocket.accept()
        await websocket.send_text("hello")
        await websocket.close()

    app.add_api_websocket_route("/v1/audio/stream", stream)
    app.add_api_websocket_route("/v1/other", stream)
    app.add_middleware(SocketGuard, guard=AccessGuard(store, lockout, permissions(),
                                                      tenancy=tenancy))
    return store, TestClient(app), seen


def test_a_socket_with_a_token_that_may_use_audio_is_let_in(tmp_path):
    store, client, seen = _socket_client(tmp_path, tenancy=True)
    token = store.issue("speaker", scopes=["infer.audio"], tenant="team-a")

    with client.websocket_connect("/v1/audio/stream", headers=_bearer(token)) as socket:
        assert socket.receive_text() == "hello"
    assert seen["tenant"] == "team-a"


@pytest.mark.parametrize("headers, path, status, code", [
    ({}, "/v1/audio/stream", 401, "unauthorized"),
    ({"Authorization": "Bearer wrong"}, "/v1/audio/stream", 401, "unauthorized"),
    (None, "/v1/other", 403, "forbidden"),
])
def test_a_socket_refused_is_answered_with_its_status_and_body(tmp_path, headers, path,
                                                               status, code):
    store, client, _seen = _socket_client(tmp_path)
    if headers is None:
        headers = _bearer(store.issue("u"))

    with pytest.raises(WebSocketDenialResponse) as caught:
        with client.websocket_connect(path, headers=headers):
            pass

    assert caught.value.status_code == status
    assert caught.value.json()["error"]["code"] == code
