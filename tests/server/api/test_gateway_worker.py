"""A gateway worker's app: which requests it serves itself (``PathSplit``), and that each of its
answers, every refusal among them, is byte for byte what the gateway's own app answers."""

from __future__ import annotations

import httpx
import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.devices import DevicesInUse
from omnia_infer.inference.engines.launch import InsufficientMemory
from omnia_infer.inference.serving.replicas.request_queue import (
    Displaced,
    LoadTimeout,
    QueueFull,
)
from omnia_infer.inference.serving.routing.saturation import Saturated
from omnia_infer.inference.serving.scheduling import EngineBusy
from omnia_infer.server.api.app import ApiApp
from omnia_infer.server.api.gateway_worker import GatewayWorkerApp, PathSplit
from omnia_infer.server.bootstrap.container import Container

REF = ModelRef("busy-model", Mode.GPU)
CHAT = {"model": "busy-model", "messages": [{"role": "user", "content": "hi"}]}


def _apps(container: Container):
    worker = GatewayWorkerApp(container.inference_service, container.tokens, container.lockout,
                              container.gateway_metrics, version=container.version).build()
    return ApiApp(container).build(), worker


async def _answer(app, method: str, path: str, **kwargs) -> tuple:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        response = await client.request(method, path, **kwargs)
    return response.status_code, sorted(response.headers.items()), response.content


def test_the_worker_serves_its_model_routes_and_health_and_relays_the_rest(tmp_path):
    _api, worker = _apps(Container(tmp_path))
    split = PathSplit.of(worker, relay=None)
    assert split.routes == {("POST", "/v1/chat/completions"), ("POST", "/v1/completions"),
                            ("POST", "/v1/embeddings"), ("POST", "/v1/audio/transcriptions"),
                            ("POST", "/v1/audio/score"),
                            ("POST", "/v1/audio/speech"), ("POST", "/v1/images/generations"),
                            ("POST", "/v1/ocr"), ("GET", "/health")}


def test_the_worker_and_the_gateway_serve_the_live_transcription_socket(tmp_path):
    """1.5: ``WebSocket /v1/audio/stream`` is a hot route of the worker (PathSplit gives it every
    WebSocket scope) and of the gateway's own app, each behind its SocketGuard: no token is
    refused at the handshake; a token reaches the route, which refuses a model it lacks."""
    import json

    from fastapi.testclient import TestClient
    from starlette.testclient import WebSocketDenialResponse

    container = Container(tmp_path)
    token = container.tokens.issue("u")
    for app in _apps(container):
        client = TestClient(app)
        with pytest.raises(WebSocketDenialResponse) as caught:
            with client.websocket_connect("/v1/audio/stream"):
                pass
        assert caught.value.status_code == 401
        with client.websocket_connect("/v1/audio/stream",
                                      headers={"Authorization": f"Bearer {token}"}) as socket:
            socket.send_text(json.dumps({"type": "start", "model": "no-such-model"}))
            event = json.loads(socket.receive_text())
        assert event["type"] == "error" and event["error"]["code"] == "unknown_model"


async def test_each_request_goes_to_its_app_and_is_counted():
    seen, counted = [], []

    def app(name):
        async def answer(scope, receive, send):
            seen.append((name, scope["method"], scope["path"]))
        return answer

    split = PathSplit(app("hot"), app("relay"), frozenset({("POST", "/v1/embeddings")}),
                      lambda: counted.append(True))
    for method, path in (("POST", "/v1/embeddings"), ("GET", "/v1/embeddings"),
                         ("GET", "/v1/models"), ("POST", "/admin/models/x/fetch")):
        await split({"type": "http", "method": method, "path": path}, None, None)
    assert seen == [("hot", "POST", "/v1/embeddings"), ("relay", "GET", "/v1/embeddings"),
                    ("relay", "GET", "/v1/models"), ("relay", "POST", "/admin/models/x/fetch")]
    assert len(counted) == 4


@pytest.mark.parametrize("raised", [
    Saturated("every replica of 'busy-model' has 8 or more requests waiting", retry_after=5),
    QueueFull("the queue is full; try again shortly"),
    Displaced("its place in the queue went to another tenant's request; try again shortly"),
    LoadTimeout("not loaded within 300s; it may still be loading, try again shortly"),
    InsufficientMemory("nvidia:0 has too little free memory"),
    DevicesInUse.everywhere(),
    EngineBusy("no GPU can take it now"),
    KeyError("busy-model"),
], ids=lambda e: type(e).__name__)
async def test_every_refusal_is_answered_as_the_gateways_own_app_answers_it(tmp_path,
                                                                             monkeypatch,
                                                                             raised):
    container = Container(tmp_path)
    monkeypatch.setattr(container.installed_models, "resolve", lambda kind, model, mode: REF)
    monkeypatch.setattr(container.installed_models, "ensure", lambda ref: None)

    async def forward(ref, method, path, body, headers, flow=None):
        raise raised

    monkeypatch.setattr(container.model_manager, "forward", forward)
    token = container.tokens.issue("parity")
    api, worker = _apps(container)
    headers = {"Authorization": f"Bearer {token}", "X-Request-Id": "same-id"}
    assert await _answer(worker, "POST", "/v1/chat/completions", json=CHAT, headers=headers) \
        == await _answer(api, "POST", "/v1/chat/completions", json=CHAT, headers=headers)


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}],
                         ids=["no-token", "wrong-token"])
async def test_the_guard_answers_as_the_gateways_own(tmp_path, headers):
    api, worker = _apps(Container(tmp_path))
    headers = {**headers, "X-Request-Id": "same-id"}
    assert await _answer(worker, "POST", "/v1/embeddings", json={}, headers=headers) \
        == await _answer(api, "POST", "/v1/embeddings", json={}, headers=headers)
    assert await _answer(worker, "GET", "/health", headers=headers) \
        == await _answer(api, "GET", "/health", headers=headers)
