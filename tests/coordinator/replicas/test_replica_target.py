"""``Replica`` whose run is on another machine (a ``target``): a request goes to the node's proxy
with the run's headers over the caller's; the unsent marker is ``NotForwarded`` (the response
closed), and so is a failed connection, which the target is told of, as it is of an answer; with
no target the request goes to the loopback port as before; a port the node finds taken is
tried once more on another, and only once."""

from __future__ import annotations

import httpx
import pytest

from omnia_infer.coordinator.replicas.replica import Replica
from omnia_infer.core.contracts.agent.node import NotForwarded, PortTaken
from omnia_infer.core.contracts.agent.protocol import REPLICA_HEADER, UNSENT_HEADER
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from tests.fakes.runs import FakeRun, serves
from tests.helpers import gpu


class Target:
    def __init__(self, answer):
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        self.told: list[str] = []

    def url(self, path):
        return "https://gpu-b.example:8724" + path

    def headers(self):
        return {"Authorization": "Bearer d4ta", REPLICA_HEADER: "m#1/2"}

    def reached(self):
        self.told.append("reached")

    def unreachable(self):
        self.told.append("unreachable")


def _launch(port, device, offload):
    return WorkerLaunch(("engine",))


def _replica(target=None):
    replica = Replica("m", _launch)
    serves(replica, 4100).target = target
    return replica


async def test_a_request_goes_to_the_proxy_with_the_runs_headers():
    seen = []

    def answer(request):
        seen.append((str(request.url), dict(request.headers), request.content))
        return httpx.Response(200, json={"ok": True})

    target = Target(answer)
    replica = _replica(target)
    response = await replica.send("POST", "/v1/chat/completions", b'{"model": "x"}',
                                 {"Authorization": "Bearer user", "X-Request-Id": "r-1",
                                  "Host": "gw.example"})
    [(url, headers, body)] = seen
    assert url == "https://gpu-b.example:8724/v1/chat/completions"
    assert headers["authorization"] == "Bearer d4ta" and headers[REPLICA_HEADER.lower()] == "m#1/2"
    assert headers["x-request-id"] == "r-1" and headers["host"] == "gpu-b.example:8724"
    assert body == b'{"model": "m"}' and response.json() == {"ok": True}
    assert target.told == ["reached"]
    await target.client.aclose()


@pytest.mark.parametrize("name", ["authorization", "Authorization", "AUTHORIZATION"])
async def test_the_callers_credentials_never_reach_the_node(name):
    """The gateway lowercases header names: the caller's token, whatever its case, is dropped,
    and exactly one Authorization goes out, the node's data token."""
    seen = []

    def answer(request):
        seen.append(request.headers)
        return httpx.Response(200, json={})

    target = Target(answer)
    await _replica(target).send("POST", "/x", b"", {
        name: "Bearer the-callers-gateway-token", "cookie": "session=1",
        "x-api-key": "k", "x-request-id": "r-1"})
    [headers] = seen
    assert headers.get_list("authorization") == ["Bearer d4ta"]
    assert "cookie" not in headers and "x-api-key" not in headers
    assert headers["x-request-id"] == "r-1"
    await target.client.aclose()


async def test_the_unsent_marker_is_not_forwarded():
    target = Target(lambda request: httpx.Response(503, headers={UNSENT_HEADER: "1"}))
    with pytest.raises(NotForwarded, match="503"):
        await _replica(target).send("POST", "/x", b"", {})
    assert target.told == ["reached"]
    await target.client.aclose()


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout])
async def test_no_connection_is_not_forwarded_and_said(error):
    def answer(request):
        raise error("no route", request=request)

    target = Target(answer)
    with pytest.raises(NotForwarded, match="could not be reached"):
        await _replica(target).send("POST", "/x", b"", {})
    assert target.told == ["unreachable"]
    await target.client.aclose()


async def test_a_503_without_the_marker_is_passed_on():
    target = Target(lambda request: httpx.Response(503, json={"error": "busy"}))
    response = await _replica(target).send("POST", "/x", b"", {})
    assert response.status_code == 503
    await target.client.aclose()


async def test_without_a_target_it_is_the_loopback_port():
    seen = []
    replica = _replica()
    await replica._client.aclose()
    replica._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: seen.append(str(request.url)) or httpx.Response(200, json={})))
    await replica.send("POST", "/v1/x", b"", {})
    await replica._client.aclose()
    assert seen == ["http://127.0.0.1:4100/v1/x"]


async def test_on_loopback_the_callers_credentials_stay_behind_too():
    seen = []
    replica = _replica()
    await replica._client.aclose()
    replica._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: seen.append(request.headers) or httpx.Response(200, json={})))
    await replica.send("POST", "/v1/x", b"", {"authorization": "Bearer t", "cookie": "c=1",
                                             "x-request-id": "r-1"})
    await replica._client.aclose()
    [headers] = seen
    assert "authorization" not in headers and "cookie" not in headers
    assert headers["x-request-id"] == "r-1"


class Host:
    """Fails each start with the next scripted error, then serves."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.ports = []

    def start(self, order, launch):
        self.ports.append(order.port)
        error = self.errors.pop(0) if self.errors else None

        class Started(FakeRun):
            async def ready(self):
                if error is not None:
                    raise error

        return Started(order)


async def test_a_taken_port_is_tried_once_more_on_another():
    replica, host = Replica("m", _launch), Host(PortTaken("port in use"))
    await replica.load(host, gpu(0))
    assert len(host.ports) == 2 and host.ports[0] != host.ports[1] and replica.running
    assert replica.generation == 2


async def test_a_second_taken_port_fails_the_start():
    host = Host(PortTaken("in use"), PortTaken("in use again"))
    with pytest.raises(PortTaken, match="again"):
        await Replica("m", _launch).load(host, gpu(0))
    assert len(host.ports) == 2


async def test_a_worker_whose_run_ended_refuses_to_send():
    """1.0 (review): a send that comes after the run ended (unloaded by a drain or the idle
    reaper while a prompt was being keyed) is refused, never sent to the old loopback port,
    which another listener may own by now; its callers take it as not sent."""
    sent: list[str] = []
    replica = _replica(Target(lambda request: sent.append(str(request.url))
                                      or httpx.Response(200)))
    # The loopback client answers too: only the ended run's own refusal can raise below.
    await replica._client.aclose()
    replica._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: sent.append(str(request.url)) or httpx.Response(200)))
    replica._run = None
    with pytest.raises(httpx.ConnectError, match="is not running"):
        await replica.send("POST", "/tokenize", b"{}", {})
    await replica._client.aclose()
    assert sent == []
