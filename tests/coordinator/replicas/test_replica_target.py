"""Where a ``Replica``'s requests go: its engine's loopback port, or, for a run on another machine,
its node's proxy, with the run's headers; what the coordinator itself asks a run (a prompt's tokens)
goes there too, and never to a run that is over. A port the node finds taken is tried once more on
another, and only once."""

from __future__ import annotations

import httpx
import pytest

from omnia_infer.coordinator.replicas.replica import CurrentRun, Replica
from omnia_infer.core.contracts.agent.node import PortTaken
from omnia_infer.core.contracts.agent.protocol import ENGINE_CONNECTION_HEADER, REPLICA_HEADER
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.process.loopback_port import LoopbackPort
from tests.fakes.runs import FakeRun, serves
from tests.helpers import gpu

NODE = {"Authorization": "Bearer d4ta", REPLICA_HEADER: "m#1/2"}


class Door:
    """A node's proxy, as its replica reaches it."""

    base_url, headers = "https://gpu-b.example:8724", NODE

    def __init__(self, answer=lambda request: httpx.Response(200, json={})):
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        self.told: list[str] = []

    def reached(self):
        self.told.append("reached")

    def unreachable(self):
        self.told.append("unreachable")


def _launch(port, device, offload):
    return WorkerLaunch(("engine",))


def _replica(door=None, **kwargs):
    replica = Replica("m", _launch, **kwargs)
    serves(replica, 4100).target = door
    return replica


def test_an_engine_on_this_machine_is_asked_at_its_port():
    replica = _replica()
    target = replica.target
    assert (target.base_url, target.proxied, dict(target.headers)) == (
        "http://127.0.0.1:4100", False, {})
    assert target.client is replica._client


def test_one_on_another_machine_through_its_nodes_proxy():
    door = Door()
    target = _replica(door).target
    assert (target.base_url, target.proxied, dict(target.headers)) == (door.base_url, True, NODE)
    assert target.client is door.client


def test_an_engine_that_keeps_no_connection_is_told_each_is_the_only_one():
    assert _replica(keeps_connections=False).target.headers == {"Connection": "close"}
    assert _replica(Door(), keeps_connections=False).target.headers == {
        **NODE, ENGINE_CONNECTION_HEADER: "close"}


class TestWhatTheCoordinatorAsksItself:
    """A prompt's tokens (``CurrentRun``, the prompt keyer's ``Engine``)."""

    async def test_it_goes_where_the_replicas_requests_go(self):
        seen = []
        door = Door(lambda request: seen.append(request) or httpx.Response(200, json=[1]))
        replica = _replica(door)
        response = await CurrentRun(replica).send("POST", "/tokenize", b"{}",
                                                  {"Content-Type": "application/json"})
        [request] = seen
        assert str(request.url) == door.base_url + "/tokenize" and response.json() == [1]
        assert request.headers["authorization"] == "Bearer d4ta" and request.content == b"{}"
        assert request.headers["content-type"] == "application/json"
        assert door.told == ["reached"] and replica.idle_seconds() < 5

    async def test_a_proxy_that_cannot_be_reached_is_counted(self):
        def refuse(request):
            raise httpx.ConnectError("no route", request=request)

        door = Door(refuse)
        with pytest.raises(httpx.ConnectError):
            await CurrentRun(_replica(door)).send("POST", "/tokenize", b"{}", {})
        assert door.told == ["unreachable"]

    async def test_a_late_failure_counts_against_the_node_it_went_to(self):
        def refuse(request):
            serves(replica, 4200).target = healthy  # put on another node meanwhile
            raise httpx.ConnectTimeout("no answer", request=request)

        dead, healthy = Door(refuse), Door()
        replica = _replica(dead)
        with pytest.raises(httpx.ConnectTimeout):
            await CurrentRun(replica).send("POST", "/tokenize", b"{}", {})
        assert (dead.told, healthy.told) == (["unreachable"], [])

    @pytest.mark.parametrize("over", [
        lambda replica: setattr(replica, "_run", None),
        lambda replica: setattr(replica, "generation", 9),
        lambda replica: setattr(replica, "retiring", True)], ids=["ended", "next-run", "retiring"])
    async def test_a_run_that_is_over_is_never_asked(self, over):
        """1.0 (review): a run unloaded (by a drain, or the idle reaper) while a prompt was being
        keyed: another listener may own its old port by now."""
        seen = []
        replica = _replica(Door(lambda request: seen.append(request) or httpx.Response(200)))
        run = CurrentRun(replica)
        over(replica)
        with pytest.raises(httpx.ConnectError, match="is over"):
            await run.send("POST", "/tokenize", b"{}", {})
        assert seen == []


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


async def test_no_run_gets_the_port_of_the_one_before_it(monkeypatch):
    """Of a system that hands out its lowest free port: a lost agent's engine may hold the last one
    still, and answer there."""
    monkeypatch.setattr(LoopbackPort, "any_free", staticmethod(
        lambda *, besides=(): next(port for port in (4100, 4101) if port not in besides)))
    replica, host = Replica("m", _launch), Host()
    for _run in range(3):
        await replica.load(host, gpu(0))
        await replica.unload("test")
    assert host.ports == [4100, 4101, 4100]


async def test_a_second_taken_port_fails_the_start():
    host = Host(PortTaken("in use"), PortTaken("in use again"))
    with pytest.raises(PortTaken, match="again"):
        await Replica("m", _launch).load(host, gpu(0))
    assert len(host.ports) == 2
