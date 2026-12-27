"""``AgentApp`` and ``ListenerSplit``: the control app answers the agent calls (401 without the
secret, Connect errors otherwise) and nothing else; a connection reaches the app of the port it
came in on, the lifespan the public app; and the public app has no agent route."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omnia_infer.bootstrap.container import Container
from omnia_infer.coordinator.agents import AgentDirectory
from omnia_infer.coordinator.agents.listener.app import AgentApp, ListenerSplit
from omnia_infer.coordinator.agents.listener.control import AgentControl, RunSecret
from omnia_infer.core.contracts.agent.protocol import AgentPaths
from omnia_infer.gateway.api.app import ApiApp

SECRET = "s3cret"


def _client(app, port=0):
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url=f"http://127.0.0.1:{port}")


def _agent_app():
    return AgentApp(AgentControl(AgentDirectory(poll_seconds=0.01), RunSecret(SECRET))).build()


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
async def test_without_the_secret_it_is_401(headers):
    async with _client(_agent_app()) as client:
        response = await client.post(AgentPaths.REGISTER, content=b'{"agent_id": "a"}',
                                     headers=headers)
    assert response.status_code == 401 and response.json()["code"] == "unauthenticated"


async def test_a_full_register_report_commands_exchange():
    auth = {"Authorization": f"Bearer {SECRET}"}
    async with _client(_agent_app()) as client:
        lease = (await client.post(AgentPaths.REGISTER, content=b'{"agent_id": "cpu"}',
                                   headers=auth)).json()
        beat = await client.post(AgentPaths.REPORT, headers=auth,
                                 content=b'{"agent_id": "cpu", "epoch": %d}' % lease["epoch"])
        batch = await client.post(AgentPaths.POLL_COMMANDS, headers=auth,
                                  content=b'{"agent_id": "cpu", "epoch": %d}' % lease["epoch"])
    assert lease["epoch"] >= 1
    assert (beat.status_code, beat.json()) == (200, {})
    assert (batch.status_code, batch.json()) == (200, {})


@pytest.mark.parametrize("method, path, status, code", [
    ("POST", "/omnia.agent.v2.AgentControl/Register", 404, "not_found"),
    ("GET", AgentPaths.REGISTER, 405, "unimplemented"),
    ("GET", "/docs", 405, "unimplemented"),
    ("GET", "/openapi.json", 405, "unimplemented"),
])
async def test_anything_else_is_a_connect_error(method, path, status, code):
    async with _client(_agent_app()) as client:
        response = await client.request(method, path,
                                        headers={"Authorization": f"Bearer {SECRET}"})
    assert (response.status_code, response.json()["code"]) == (status, code)


async def test_the_split_routes_by_port_and_gives_the_lifespan_to_the_public_app():
    seen = []

    def app(name):
        async def asgi(scope, receive, send):
            seen.append((name, scope["type"]))
            if scope["type"] == "http":
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": name.encode()})

        return asgi

    split = ListenerSplit(app("public"), app("agents"), agents_port=4321)
    async with _client(split, 4321) as client:
        assert (await client.post("/x")).text == "agents"
    async with _client(split, 8721) as client:
        assert (await client.get("/health")).text == "public"
    await split({"type": "lifespan"}, None, None)
    assert seen == [("agents", "http"), ("public", "http"), ("public", "lifespan")]


def test_the_public_app_has_no_agent_route(tmp_path):
    app: FastAPI = ApiApp(Container(tmp_path)).build()
    assert not [r for r in app.routes if "AgentControl" in getattr(r, "path", "")]
    with TestClient(app) as client:
        response = client.post(AgentPaths.REGISTER, content=b"{}")
    assert response.status_code in (401, 404)
