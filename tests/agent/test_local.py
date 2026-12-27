"""``LocalAgent``: this machine as one in-process agent: its inventory (the probes' flags set
here), each replica's state, the orders it carries out on the replica processes, and the
engines' own load read from their gauges; once with a real engine process."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import sys
import threading
import urllib.request

import httpx
import pytest

from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.agent.processes.engine_process import EngineProcess, ProcessHost
from omnia_infer.coordinator.replicas.replica import Replica
from omnia_infer.core.contracts.agent.messages import LoadOrder, ReplicaState
from omnia_infer.core.contracts.agent.node import ReplicaStartFailed
from omnia_infer.core.contracts.engine.gauges import EngineGauges, EngineLoad
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.devices import Device, Eligibility, EligibilityCode
from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.text.backends.vllm.engine import VllmEngine
from tests.fakes.engine import FakeEngine
from tests.fakes.engine_server import FakeEngineServer
from tests.fakes.runs import FakeHost
from tests.helpers import fake_probe, free_port, gpu, until

FOREIGN = dataclasses.replace(gpu(1), owners_known=True, foreign_apps=1)


class Listed:
    """A replica process as the agent sees it, with nothing behind it but what a test sets."""

    def __init__(self, replica_id="m#1", *, port=0, gauges=VllmEngine.gauges, running=True,
                 loading=False):
        self.replica_id, self.model_id, self.port, self.offload = replica_id, "m", port, 0.0
        self.generation = 1
        self.launch_spec = WorkerLaunch(argv=("m",), gauges=gauges)
        self.running, self.loading = running, loading
        self.device = gpu(0) if running else None
        self.unloaded: list[str] = []

    def idle_seconds(self):
        return 3.0

    async def load(self, host, device, *, offload=0.0, launched=None):
        self.running, self.device, self.offload = True, device, offload

    async def unload(self, reason):
        self.unloaded.append(reason)
        self.running, self.device = False, None


class TestInventory:
    def test_it_sets_the_probes_flags_and_reports_their_devices(self):
        probe = fake_probe([gpu(0, used=900, util=50)])
        agent = LocalAgent({"nvidia": probe}, FakeHost(), exclusive=True, user_exclusive=False)
        assert (probe.exclusive, probe.user_exclusive) == (True, False)
        [card] = agent.inventory("nvidia").devices
        assert card.device.exclusive and card.device.is_free
        assert card.eligibility == Eligibility(True, Eligibility.OFF)

    def test_another_users_card_is_not_eligible(self):
        agent = LocalAgent({"nvidia": fake_probe([gpu(0), FOREIGN])}, FakeHost())
        eligible = [d.eligibility.eligible for d in agent.inventory("nvidia").devices]
        assert eligible == [True, False]

    def test_its_own_model_under_an_id_this_machine_lacks_keeps_the_card(self):
        """nvidia-smi names it by another PID namespace's id: the next model still fits here."""
        cards = [dataclasses.replace(gpu(0), owners_known=True)]
        probe, replicas = fake_probe(cards), []
        probe.list_devices = lambda: list(cards)
        agent = LocalAgent({"nvidia": probe}, FakeHost(), processes=lambda: replicas)
        assert agent.inventory("nvidia").devices[0].eligibility.eligible

        replicas.append(Listed())
        cards[0] = dataclasses.replace(cards[0], has_compute_apps=True, foreign_apps=1)
        probe.hidden_apps = {cards[0].id: frozenset({900})}
        [card] = agent.inventory("nvidia").devices
        assert card.eligibility == Eligibility(True, Eligibility.OURS, EligibilityCode.OURS)
        assert (card.device.own_apps, card.device.foreign_apps) == (1, 0)

        cards[0] = dataclasses.replace(cards[0], foreign_apps=2)  # and one seen as another's
        [card] = agent.inventory("nvidia").devices
        assert not card.eligibility.eligible

    def test_one_inventory_is_one_probe_read(self):
        probe = fake_probe([gpu(0), gpu(1)])
        reads = []
        probe.list_devices = lambda: reads.append(1) or [gpu(0), gpu(1)]
        agent = LocalAgent({"nvidia": probe}, FakeHost())
        agent.inventory("nvidia")
        agent.inventory("nvidia")
        assert len(reads) == 2

    def test_the_probes_are_kept_by_reference(self):
        probes = {}
        agent = LocalAgent(probes, FakeHost())
        probes["cpu"] = fake_probe([gpu(0, backend="cpu")], backend="cpu")
        assert agent.slices() == ("cpu",)


class TestReplicaStates:
    async def test_stopped_starting_ready_draining_stopped(self):
        host = FakeHost()
        host.hold("m")
        replica = Replica("m", lambda port, device, offload: None)
        agent = LocalAgent({}, host, processes=lambda: [replica])

        def state():
            return agent.replicas()[0].state

        assert state() is ReplicaState.STOPPED
        launched = []
        loading = asyncio.create_task(agent.load(LoadOrder(replica.replica_id, gpu(0), 0.25),
                                                 launched=lambda: launched.append(state())))
        await until(lambda: launched)
        assert launched == [ReplicaState.STARTING] and state() is ReplicaState.STARTING
        host.ready["m"].set()
        report = await loading
        assert (report.state, report.device, report.offload) == (ReplicaState.READY, gpu(0),
                                                                 0.25)
        assert [(o.model, o.device, o.offload) for o in host.orders] == [("m", gpu(0), 0.25)]
        agent.drain(replica.replica_id)
        assert state() is ReplicaState.DRAINING
        await replica.unload("gone by itself")  # the idle reaper's way: not through the agent
        assert state() is ReplicaState.STOPPED  # stopped wins over draining
        agent.undrain(replica.replica_id)
        assert state() is ReplicaState.STOPPED

    async def test_an_order_reaches_its_own_replica_only(self):
        one, two = Listed("a#1", running=False), Listed("b#2", running=False)
        agent = LocalAgent({}, FakeHost(), processes=lambda: [one, two])
        await agent.load(LoadOrder("b#2", gpu(1), 0.1))
        assert not one.running and (two.device, two.offload) == (gpu(1), 0.1)

    async def test_unload_passes_its_reason_and_clears_the_drain_mark(self):
        replica = Listed()
        agent = LocalAgent({}, FakeHost(), processes=lambda: [replica])
        agent.drain("m#1")
        await agent.unload("m#1", "making room for another model")
        assert replica.unloaded == ["making room for another model"]
        await replica.load(None, gpu(0))
        assert agent.replicas()[0].state is ReplicaState.READY

    def test_a_report_carries_port_offload_and_idle_time(self):
        replica = Listed(port=41000)
        replica.offload = 0.2
        [report] = LocalAgent({}, FakeHost(), processes=lambda: [replica]).replicas()
        assert (report.port, report.offload, report.idle_seconds) == (41000, 0.2, 3.0)
        stopped = Listed(running=False)
        stopped.offload = 0.2
        [report] = LocalAgent({}, FakeHost(), processes=lambda: [stopped]).replicas()
        assert (report.device, report.offload) == (None, 0.0)


def _chat(url: str) -> None:
    request = urllib.request.Request(f"{url}/v1/chat/completions", data=b'{"max_tokens": 2}',
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as reply:
        reply.read()


class TestEngineLoad:
    async def test_a_ready_replicas_gauges_are_read_and_follow_a_held_request(self):
        with FakeEngineServer() as engine:
            replica = Listed(port=engine.port)
            agent = LocalAgent({}, FakeHost(), processes=lambda: [replica])
            assert (await agent.engine_load()).replicas[0].load == EngineLoad(0, 0, 0.0)

            engine.gate.clear()
            asking = threading.Thread(target=_chat, args=(engine.url,))
            asking.start()
            await until(lambda: engine.running == 1)
            [held] = (await agent.engine_load()).replicas
            engine.gate.set()
            await asyncio.to_thread(asking.join)
        assert (held.replica_id, held.model) == ("m#1", "m")
        assert held.load == EngineLoad(1, 0, 1 / 16)

    async def test_unknown_without_gauges_while_starting_or_when_nobody_answers(self):
        with FakeEngineServer() as engine:
            replicas = [Listed("none#1", port=engine.port, gauges=EngineGauges()),
                        Listed("starting#2", port=engine.port, loading=True),
                        Listed("deaf#3", port=free_port()),
                        Listed("stopped#4", port=engine.port, running=False)]
            snapshot = await LocalAgent({}, FakeHost(), processes=lambda: replicas).engine_load()
        assert snapshot.agent_id == "local"
        assert [(r.replica_id, r.load) for r in snapshot.replicas] == [
            ("none#1", EngineLoad()), ("starting#2", EngineLoad()), ("deaf#3", EngineLoad())]

    async def test_a_status_other_than_200_is_unknown(self):
        with FakeEngineServer() as engine:
            gauges = dataclasses.replace(VllmEngine.gauges, path="/slots")
            replica = Listed(port=engine.port, gauges=gauges)
            agent = LocalAgent({}, FakeHost(), processes=lambda: [replica])
            [read] = (await agent.engine_load()).replicas
        assert read.load == EngineLoad()


class TestUnpublishedGauges:
    """One client for every scrape; a run whose engine says its gauges path is not there
    (404, or llama.cpp's 501 under ``--no-slots``) is said once and never asked again."""

    @staticmethod
    def _agent(replicas, status):
        asked: list[str] = []

        def answer(request: httpx.Request) -> httpx.Response:
            asked.append(request.url.path)
            return httpx.Response(status, json={"error": {"code": status}})

        agent = LocalAgent({}, FakeHost(), processes=lambda: replicas)
        agent._client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        return agent, asked

    @pytest.mark.parametrize("status", [404, 501])
    async def test_it_is_asked_once_per_run_and_said_once(self, status, caplog):
        replica = Listed(gauges=EngineGauges.slots())
        agent, asked = self._agent([replica], status)
        with caplog.at_level(logging.INFO, logger="omnia_infer.agent.local"):
            for _ in range(3):
                [read] = (await agent.engine_load()).replicas
                assert read.load == EngineLoad()
        assert asked == ["/slots"]
        assert len([r for r in caplog.records if "publishes no load" in r.getMessage()]) == 1
        replica.generation = 2  # a new run may publish: asked again
        await agent.engine_load()
        await agent._client.aclose()
        assert asked == ["/slots", "/slots"]

    async def test_another_refusal_is_asked_again(self):
        agent, asked = self._agent([Listed()], 503)
        for _ in range(2):
            await agent.engine_load()
        await agent._client.aclose()
        assert asked == ["/metrics", "/metrics"]

    async def test_one_client_serves_every_scrape(self):
        with FakeEngineServer() as engine:
            agent = LocalAgent({}, FakeHost(), processes=lambda: [Listed(port=engine.port)])
            await agent.engine_load()
            client = agent._client
            await agent.engine_load()
            assert agent._client is client and not client.is_closed
            await client.aclose()


CARD = Device(backend="cpu", index=0, name="cpu", memory_total_mib=0)


async def test_a_cancelled_load_frees_its_device_and_ends_its_engine(tmp_path):
    """Who asked for a cold model is gone, or the server stops: nothing stays on the card."""
    model = ServedModel(id="fake-model", kind="text", mode="gpu")
    engine = FakeEngine(load_seconds=60)
    replica = Replica("fake-model", lambda port, device, offload: engine.launch(
        model, device, EngineEnv(tmp_path, tmp_path), port))
    agent = LocalAgent({}, ProcessHost(tmp_path), processes=lambda: [replica])
    loading = asyncio.ensure_future(agent.load(LoadOrder(replica.replica_id, CARD)))
    await until(lambda: not LoopbackPort(replica.port).is_free())  # its engine listens there
    assert replica.device == CARD and agent.replicas()[0].state is ReplicaState.STARTING
    loading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await loading
    assert replica.device is None and agent.replicas()[0].state is ReplicaState.STOPPED
    assert LoopbackPort(replica.port).is_free()


async def test_an_engine_that_dies_while_it_starts_says_why(tmp_path):
    says = "print('loading'); print('model file not found: weights.gguf'); raise SystemExit(3)"
    replica = Replica("m", lambda port, device, offload: WorkerLaunch((sys.executable, "-c", says)))
    agent = LocalAgent({}, ProcessHost(tmp_path), processes=lambda: [replica])
    with pytest.raises(ReplicaStartFailed) as failed:
        await agent.load(LoadOrder(replica.replica_id, CARD))
    assert str(failed.value) == ("'m' exited with code 3 during startup: model file not found: "
                                 "weights.gguf; see logs/m.log")
    assert replica.device is None and agent.replicas()[0].state is ReplicaState.STOPPED


async def test_a_real_engine_process_from_load_to_unload(monkeypatch, tmp_path):
    """:class:`FakeEngine`'s process: ready through the agent, its gauges read, unloaded, and its
    port free again."""
    monkeypatch.setattr(EngineProcess, "startup_poll_seconds", 0.05)
    model = ServedModel(id="fake-model", kind="text", mode="gpu", required_mib=1000)

    def launch_factory(port, device, offload):
        return FakeEngine(load_seconds=0.2).launch(model, device, EngineEnv(tmp_path, tmp_path),
                                                   port)

    replica = Replica("fake-model", launch_factory)
    agent = LocalAgent({}, ProcessHost(tmp_path), processes=lambda: [replica])
    try:
        report = await agent.load(LoadOrder(replica.replica_id, CARD))
        assert (report.state, report.port, report.device) == (ReplicaState.READY, replica.port,
                                                              CARD)
        assert replica.launch_spec.device_mib == 1000
        [read] = (await agent.engine_load()).replicas
        assert read.load == EngineLoad(0, 0, 0.0)
    finally:
        await agent.unload(replica.replica_id, "test over")
    assert agent.replicas()[0].state is ReplicaState.STOPPED
    assert LoopbackPort(replica.port).is_free()
