"""``ModelManager`` as the coordinator over its ``LocalAgent``: every cold load, eviction and
drain is ordered through the agent, and the probes are read exactly as often as in 0.10."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.inference.agents.local.in_process import LocalAgent
from omnia_infer.inference.agents.messages import ReplicaState
from omnia_infer.inference.serving.model_manager import ModelManager
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout
from tests.helpers import FakeWorkers, fake_probe, gpu, until


def _ref(model_id: str) -> ModelRef:
    return ModelRef(model_id, Mode.GPU)


@pytest.fixture
def orders(monkeypatch):
    """Every load and unload the agent is ordered to carry out, in order."""
    seen: list[tuple] = []
    load, unload = LocalAgent.load, LocalAgent.unload

    async def spy_load(agent, order, *, launched=None):
        seen.append(("load", order))
        return await load(agent, order, launched=launched)

    async def spy_unload(agent, replica_id, reason):
        seen.append(("unload", replica_id, reason))
        await unload(agent, replica_id, reason)

    monkeypatch.setattr(LocalAgent, "load", spy_load)
    monkeypatch.setattr(LocalAgent, "unload", spy_unload)
    return seen


class Card:
    """One 24000 MiB card whose used memory is what the manager runs on it; counts its reads."""

    def __init__(self, tmp_path, sizes, *, load_wait_seconds=5.0, offloadable=False):
        self.reads = 0
        self.probe = fake_probe([])
        self.probe.list_devices = self._read
        self.manager = ModelManager({"nvidia": self.probe}, max_gpus=1,
                                    load_wait_seconds=load_wait_seconds, exclusive=True)
        self.pools = {}
        for model_id, mib in sizes.items():
            pool = WorkerPool(model_id, mib, tmp_path, offloadable=offloadable,
                              launch_factory=lambda port, device, offload: None)
            self.manager.register(_ref(model_id), "text", pool, "nvidia", "llamacpp")
            self.pools[model_id] = pool

    def _read(self):
        self.reads += 1
        used = sum(pool.on_device_mib(w) for pool in self.pools.values()
                   for w in pool.workers if w.running)
        return [gpu(0, used=used, total=24000)]

    def replica(self, model_id):
        return self.pools[model_id].workers[0].replica_id

    def state(self, model_id):
        replica_id = self.replica(model_id)
        return next(r.state for r in self.manager.agent.replicas() if r.replica_id == replica_id)

    def ask(self, model_id: str) -> asyncio.Task:
        return asyncio.create_task(self.manager.forward(_ref(model_id), "POST", "/x", b"{}", {}))


def test_the_manager_builds_the_local_agent_over_its_own_probes():
    probe = fake_probe([gpu(0)])
    manager = ModelManager({"nvidia": probe}, exclusive=True, user_exclusive=False)
    assert manager.agent.agent_id == "local" and manager.agent.slices() == ("nvidia",)
    assert (probe.exclusive, probe.user_exclusive) == (True, False)
    manager.probes["busy"] = fake_probe([gpu(1)])
    assert manager.agent.slices() == ("nvidia", "busy")


async def test_a_cold_load_is_one_order_with_placements_device_and_offload(tmp_path,
                                                                            monkeypatch, orders):
    fakes = FakeWorkers(monkeypatch)
    card = Card(tmp_path, {"big": 26000}, offloadable=True)
    assert (await card.ask("big"))[0] == "big on nvidia:0"
    [(command, order)] = orders
    assert command == "load" and order.replica_id == card.replica("big")
    assert (order.device.id, order.offload) == ("nvidia:0", 0.08)
    assert fakes.launched == [("big", "nvidia:0", 0.08)]
    assert card.state("big") is ReplicaState.READY


async def test_an_idle_model_is_unloaded_through_the_agent(tmp_path, monkeypatch, orders):
    fakes = FakeWorkers(monkeypatch)
    card = Card(tmp_path, {"a": 20000, "z": 20000})
    await card.ask("a")
    await card.ask("z")
    assert [c[0] for c in orders] == ["load", "unload", "load"]
    assert orders[1] == ("unload", card.replica("a"), "making room for another model")
    assert fakes.unloaded == ["a"] and card.state("a") is ReplicaState.STOPPED


async def test_a_busy_model_reads_draining_while_a_load_waits_and_ready_after(tmp_path,
                                                                             monkeypatch,
                                                                             orders):
    fakes = FakeWorkers(monkeypatch)
    card = Card(tmp_path, {"a": 20000, "z": 8000}, load_wait_seconds=0.3)
    fakes.hold(fakes.reply, "a")
    a = card.ask("a")
    await until(lambda: card.pools["a"].in_flight())
    z = card.ask("z")
    await until(lambda: card.pools["a"].draining)
    assert card.state("a") is ReplicaState.DRAINING

    with pytest.raises(LoadTimeout):
        await z
    await until(lambda: not card.pools["a"].draining)
    assert card.state("a") is ReplicaState.READY
    fakes.reply["a"].set()
    assert (await a)[0] == "a on nvidia:0"
    assert [c[0] for c in orders] == ["load"] and fakes.unloaded == []


async def test_a_drained_model_goes_through_the_agent_once_it_is_idle(tmp_path, monkeypatch,
                                                                      orders):
    fakes = FakeWorkers(monkeypatch)
    card = Card(tmp_path, {"a": 20000, "z": 8000})
    fakes.hold(fakes.reply, "a")
    a = card.ask("a")
    await until(lambda: card.pools["a"].in_flight())
    z = card.ask("z")
    await until(lambda: card.pools["a"].draining)
    fakes.reply["a"].set()
    await asyncio.wait_for(asyncio.gather(a, z), 2)
    assert orders[1] == ("unload", card.replica("a"), "making room for another model")
    assert card.state("a") is ReplicaState.STOPPED and not card.pools["a"].draining


@pytest.mark.parametrize(("sizes", "busy", "reads"), [
    ({"a": 8000, "b": 8000}, False, 2),   # a: best fit beside a held model
    ({"a": 20000, "z": 20000}, False, 3),  # c: an idle model unloaded
    ({"a": 20000, "z": 8000}, True, 4),   # e: a busy model drained, then unloaded
], ids=["best_fit", "after_unload", "after_drain"])
async def test_the_probe_is_read_as_often_as_in_0_10(tmp_path, monkeypatch, sizes, busy, reads):
    """The counts 0.10.1 makes in the same scenarios: one probe read per placement step."""
    fakes = FakeWorkers(monkeypatch)
    card = Card(tmp_path, sizes)
    first, second = sizes
    if busy:
        fakes.hold(fakes.reply, first)
    asked = card.ask(first)
    await until(lambda: card.pools[first].in_flight() or asked.done())
    then = card.ask(second)
    if busy:
        await until(lambda: card.pools[first].draining)
        fakes.reply[first].set()
    await asyncio.wait_for(asyncio.gather(asked, then), 2)
    assert card.reads == reads
