"""``Worker`` whose run is on another machine (a ``target``): a request goes to the node's proxy
with the run's headers over the caller's; the unsent marker is ``NotForwarded`` (the response
closed), and so is a failed connection, which the target is told of, as it is of an answer; with
no target the request goes to the loopback port as before; a port the node finds taken is
tried once more on another, and only once."""

from __future__ import annotations

import httpx
import pytest

from omnia_infer.coordinator.replicas.replica import PortInUse, Worker, WorkerStartFailed
from omnia_infer.core.contracts.agent.node import NotForwarded, PortTaken
from omnia_infer.core.contracts.agent.protocol import REPLICA_HEADER, UNSENT_HEADER
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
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


class Run:
    def __init__(self, target=None):
        self.target = target
        self.pid = 0

    def poll(self):
        return None


def _worker(tmp_path, target=None):
    worker = Worker("m", lambda port, device, offload: WorkerLaunch(("engine",)), 4100, tmp_path)
    worker._group, worker._device = Run(target), gpu(0)
    return worker


async def test_a_request_goes_to_the_proxy_with_the_runs_headers(tmp_path):
    seen = []

    def answer(request):
        seen.append((str(request.url), dict(request.headers), request.content))
        return httpx.Response(200, json={"ok": True})

    target = Target(answer)
    worker = _worker(tmp_path, target)
    response = await worker.send("POST", "/v1/chat/completions", b'{"model": "x"}',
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
async def test_the_callers_credentials_never_reach_the_node(tmp_path, name):
    """The gateway lowercases header names: the caller's token, whatever its case, is dropped,
    and exactly one Authorization goes out, the node's data token."""
    seen = []

    def answer(request):
        seen.append(request.headers)
        return httpx.Response(200, json={})

    target = Target(answer)
    await _worker(tmp_path, target).send("POST", "/x", b"", {
        name: "Bearer the-callers-gateway-token", "cookie": "session=1",
        "x-api-key": "k", "x-request-id": "r-1"})
    [headers] = seen
    assert headers.get_list("authorization") == ["Bearer d4ta"]
    assert "cookie" not in headers and "x-api-key" not in headers
    assert headers["x-request-id"] == "r-1"
    await target.client.aclose()


async def test_the_unsent_marker_is_not_forwarded(tmp_path):
    target = Target(lambda request: httpx.Response(503, headers={UNSENT_HEADER: "1"}))
    with pytest.raises(NotForwarded, match="503"):
        await _worker(tmp_path, target).send("POST", "/x", b"", {})
    assert target.told == ["reached"]
    await target.client.aclose()


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout])
async def test_no_connection_is_not_forwarded_and_said(tmp_path, error):
    def answer(request):
        raise error("no route", request=request)

    target = Target(answer)
    with pytest.raises(NotForwarded, match="could not be reached"):
        await _worker(tmp_path, target).send("POST", "/x", b"", {})
    assert target.told == ["unreachable"]
    await target.client.aclose()


async def test_a_503_without_the_marker_is_passed_on(tmp_path):
    target = Target(lambda request: httpx.Response(503, json={"error": "busy"}))
    response = await _worker(tmp_path, target).send("POST", "/x", b"", {})
    assert response.status_code == 503
    await target.client.aclose()


async def test_without_a_target_it_is_the_loopback_port(tmp_path):
    seen = []
    worker = _worker(tmp_path)
    await worker._client.aclose()
    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: seen.append(str(request.url)) or httpx.Response(200, json={})))
    await worker.send("POST", "/v1/x", b"", {})
    await worker._client.aclose()
    assert seen == ["http://127.0.0.1:4100/v1/x"]


async def test_on_loopback_the_callers_credentials_stay_behind_too(tmp_path):
    seen = []
    worker = _worker(tmp_path)
    await worker._client.aclose()
    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: seen.append(request.headers) or httpx.Response(200, json={})))
    await worker.send("POST", "/v1/x", b"", {"authorization": "Bearer t", "cookie": "c=1",
                                             "x-request-id": "r-1"})
    await worker._client.aclose()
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

        class Started(Run):
            async def spawned(self):
                pass

            async def ready(self):
                if error is not None:
                    raise error

            def terminate(self):
                pass

            kill = terminate

            async def exited(self, within):
                return True

            async def gone(self, within):
                return True

        return Started()


async def test_a_taken_port_is_tried_once_more_on_another(tmp_path):
    worker = Worker("m", lambda port, device, offload: WorkerLaunch(("engine",)), 4100, tmp_path)
    host = Host(PortTaken("port in use"))
    await worker.load(gpu(0), host=host)
    assert len(host.ports) == 2 and host.ports[0] != host.ports[1] and worker.running
    assert worker.generation == 2


async def test_a_second_taken_port_fails_the_start(tmp_path):
    worker = Worker("m", lambda port, device, offload: WorkerLaunch(("engine",)), 4100, tmp_path)
    host = Host(PortTaken("in use"), PortTaken("in use again"))
    with pytest.raises(PortTaken, match="again"):
        await worker.load(gpu(0), host=host)
    assert len(host.ports) == 2


def test_a_local_taken_port_is_both_a_start_failure_and_port_taken():
    assert issubclass(PortInUse, WorkerStartFailed) and issubclass(PortInUse, PortTaken)


async def test_a_worker_whose_run_ended_refuses_to_send(tmp_path):
    """1.0 (review): a send that comes after the run ended (unloaded by a drain or the idle
    reaper while a prompt was being keyed) is refused, never sent to the old loopback port,
    which another listener may own by now; its callers take it as not sent."""
    sent: list[str] = []
    worker = _worker(tmp_path, Target(lambda request: sent.append(str(request.url))
                                      or httpx.Response(200)))
    # The loopback client answers too: only the ended run's own refusal can raise below.
    await worker._client.aclose()
    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: sent.append(str(request.url)) or httpx.Response(200)))
    worker._group = None
    with pytest.raises(httpx.ConnectError, match="is not running"):
        await worker.send("POST", "/tokenize", b"{}", {})
    await worker._client.aclose()
    assert sent == []
