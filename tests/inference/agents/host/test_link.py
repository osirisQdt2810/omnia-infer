"""``CoordinatorLink``: the bearer on every call, proto3 JSON both ways, 401/404 refused for
good, anything else (or no answer) down for now, and no proxy from the environment."""

from __future__ import annotations

import json

import httpx
import pytest

from omnia_infer.inference.agents.host import CoordinatorLink, LinkDown, LinkRefused
from omnia_infer.inference.agents.protocol import (
    AgentPaths,
    CommandPoll,
    Registration,
    Report,
)


def _link(handler):
    return CoordinatorLink("http://127.0.0.1:9", "s3cret", transport=httpx.MockTransport(handler))


async def test_each_call_carries_the_bearer_and_proto3_json():
    seen = []

    def handler(request: httpx.Request):
        seen.append((request.url.path, request.headers["authorization"],
                     json.loads(request.content)))
        replies = {AgentPaths.REGISTER: {"epoch": 4, "lease_seconds": 5, "heartbeat_seconds": 1,
                                         "poll_seconds": 2},
                   AgentPaths.REPORT: {"reregister": True},
                   AgentPaths.POLL_COMMANDS: {"commands": [{"command_id": 1, "unload": {
                       "replica_id": "m#1", "generation": 2}}]}}
        return httpx.Response(200, json=replies[request.url.path])

    link = _link(handler)
    lease = await link.register(Registration("nvidia-0", "0.13.0", 7))
    beat = await link.report(Report("nvidia-0", 4))
    batch = await link.commands(CommandPoll("nvidia-0", 4, 0), wait=0.1)
    await link.aclose()
    assert (lease.epoch, lease.lease_seconds, beat.reregister) == (4, 5.0, True)
    assert batch.commands[0].unload.generation == 2
    assert [path for path, _auth, _body in seen] == [
        AgentPaths.REGISTER, AgentPaths.REPORT, AgentPaths.POLL_COMMANDS]
    assert all(auth == "Bearer s3cret" for _path, auth, _body in seen)
    assert seen[0][2] == {"agent_id": "nvidia-0", "agent_version": "0.13.0", "pid": 7}
    assert seen[2][2] == {"agent_id": "nvidia-0", "epoch": 4}


@pytest.mark.parametrize("status", [401, 403, 404])
async def test_a_refusal_is_for_good(status):
    link = _link(lambda request: httpx.Response(status, json={"code": "unauthenticated"}))
    with pytest.raises(LinkRefused, match=str(status)):
        await link.register(Registration("x"))


@pytest.mark.parametrize("reply", [httpx.Response(500, text="boom"),
                                   httpx.Response(503, text="later"),
                                   httpx.Response(200, text="not json"),
                                   httpx.Response(200, json=[1, 2])])
async def test_anything_else_is_down_for_now(reply):
    link = _link(lambda request: reply)
    with pytest.raises(LinkDown):
        await link.report(Report("x", 1))


async def test_no_answer_is_down():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LinkDown, match="ConnectError"):
        await _link(handler).register(Registration("x"))


def test_no_proxy_is_taken_from_the_environment(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example.com:3128")
    link = CoordinatorLink("http://127.0.0.1:9", "s")
    assert link._client._trust_env is False
