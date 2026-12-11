"""``AgentControl``: the run's secret compared in constant time, a node token naming its node,
each body read as its v1 message and the reply written as proto3 JSON, and every refusal a
Connect error (400, 401, 403, 404)."""

from __future__ import annotations

import hmac
import json

import pytest

from omnia_infer.inference.agents.coordinator import AgentDirectory
from omnia_infer.inference.agents.protocol import AgentPaths
from omnia_infer.server.services.agent_control import (
    AgentControl,
    AgentDenied,
    NodeTokens,
    RunSecret,
)
from omnia_infer.server.services.tokens import TokenStore

SECRET = "the-run-secret"
BEARER = f"Bearer {SECRET}"


def _control():
    return AgentControl(AgentDirectory(poll_seconds=0.01, epoch_start=1), RunSecret(SECRET))


def test_the_secret_is_compared_in_constant_time(monkeypatch):
    compared = []
    real = hmac.compare_digest

    def spy(a, b):
        compared.append((a, b))
        return real(a, b)

    monkeypatch.setattr(hmac, "compare_digest", spy)
    run = RunSecret(SECRET)
    assert run.identify(BEARER) == "" and run.identify(f"bearer {SECRET}") == ""
    assert run.identify("Bearer wrong") is None and run.identify(SECRET) is None
    assert run.identify("") is None
    assert (b"wrong", SECRET.encode()) in compared


def test_a_node_token_names_its_node(tmp_path):
    store = TokenStore(tmp_path / "node_tokens.json")
    token = store.issue("gpu-b")
    nodes = NodeTokens(store)
    assert nodes.identify(f"Bearer {token}") == "gpu-b"
    assert nodes.identify("Bearer wrong") is None and nodes.identify("") is None
    assert RunSecret(SECRET).identify(f"Bearer {token}") is None


async def test_a_node_is_registered_under_its_token_and_a_refusal_is_403(tmp_path):
    store = TokenStore(tmp_path / "node_tokens.json")
    bearer = f"Bearer {store.issue('gpu-b')}"
    directory = AgentDirectory(poll_seconds=0.01)
    control = AgentControl(directory, NodeTokens(store))
    body = {"agent_id": "gpu-b", "data_url": "https://gpu-b.example:8724"}
    lease = await control.call(AgentPaths.REGISTER, bearer, json.dumps(body).encode())
    assert lease["data_token"] and directory.session("gpu-b").node == "gpu-b"
    with pytest.raises(AgentDenied) as denied:
        await control.call(AgentPaths.REGISTER, bearer,
                           json.dumps({**body, "agent_id": "gpu-c"}).encode())
    assert (denied.value.status, denied.value.body()["code"]) == (403, "permission_denied")
    report = json.dumps({"agent_id": "gpu-b", "epoch": lease["epoch"]}).encode()
    assert await control.call(AgentPaths.REPORT, bearer, report) == {}
    run = AgentControl(directory, RunSecret(SECRET))
    assert await run.call(AgentPaths.REPORT, BEARER, report) == {"reregister": True}


async def test_a_register_report_commands_exchange():
    control = _control()
    lease = await control.call(AgentPaths.REGISTER, BEARER,
                               json.dumps({"agent_id": "cpu", "agentVersion": "0.13.0"}).encode())
    assert lease == {"epoch": 1, "lease_seconds": 5.0, "heartbeat_seconds": 1.0,
                     "poll_seconds": 0.01}
    assert await control.call(AgentPaths.REPORT, BEARER, b'{"agent_id": "cpu", "epoch": 1}') \
        == {}
    assert await control.call(AgentPaths.REPORT, BEARER, b'{"agent_id": "cpu", "epoch": 9}') \
        == {"reregister": True}
    assert await control.call(AgentPaths.POLL_COMMANDS, BEARER,
                              b'{"agent_id": "cpu", "epoch": 1}') == {}


@pytest.mark.parametrize("path, authorization, body, status, code", [
    ("/omnia.agent.v2.AgentControl/Register", BEARER, b"{}", 404, "not_found"),
    (AgentPaths.REGISTER, "Bearer wrong", b'{"agent_id": "cpu"}', 401, "unauthenticated"),
    (AgentPaths.REGISTER, "", b'{"agent_id": "cpu"}', 401, "unauthenticated"),
    (AgentPaths.REGISTER, BEARER, b"not json", 400, "invalid_argument"),
    (AgentPaths.REGISTER, BEARER, b'{"pid": -1, "agent_id": "cpu"}', 400, "invalid_argument"),
    (AgentPaths.REGISTER, BEARER, b"{}", 400, "invalid_argument"),
    (AgentPaths.REPORT, BEARER, b"[]", 400, "invalid_argument"),
])
async def test_each_refusal_is_a_connect_error(path, authorization, body, status, code):
    with pytest.raises(AgentDenied) as denied:
        await _control().call(path, authorization, body)
    assert (denied.value.status, denied.value.body()["code"]) == (status, code)
    assert denied.value.body()["message"]


def test_it_knows_exactly_the_v1_paths():
    control = _control()
    assert all(control.knows(p) for p in (AgentPaths.REGISTER, AgentPaths.REPORT,
                                           AgentPaths.POLL_COMMANDS))
    assert not control.knows("/agent/v1/register")
