"""``ModelManager`` across machines: each load's and spare's devices are its agent's
``accepts`` for the entry's engine, model and mode (``LocalAgent``: every device), and an offload
reads the RAM of the seat's own machine."""

from __future__ import annotations

import dataclasses

from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.model_manager import ModelManager
from omnia_infer.coordinator.placement.placement import Placement
from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.core.devices import Device
from tests.fakes.agent import FakeAgent
from tests.fakes.runs import FakeHost
from tests.helpers import fake_probe, gpu


def _host(node, free_mib):
    return Device("cpu", 0, "cpu", 64000, 64000 - free_mib, node=node)


class Agent(FakeAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.asked = []

    def accepts(self, engine, model, mode):
        self.asked.append((engine, model, mode))
        return lambda device: device.node == "gpu-b"


def _manager(tmp_path, agent):
    manager = ModelManager({}, agent_factory=lambda replicas: agent)
    pool = ReplicaPool("m", 8000, max_replicas=2,
                      launch_factory=lambda port, device, offload: None)
    manager.register(ModelRef("m", Mode.GPU), "text", pool, "nvidia", "vllm")
    return manager, manager._entries[ModelRef("m", Mode.GPU)]


async def test_a_load_and_a_spare_take_the_agents_accepts(tmp_path, monkeypatch):
    agent = Agent({"nvidia": [gpu(0), dataclasses.replace(gpu(0), node="gpu-b")]})
    manager, entry = _manager(tmp_path, agent)
    given = []

    async def place(self, need, residents, **kwargs):
        given.append(kwargs["accepts"])

    async def place_spare(self, need, residents, **kwargs):
        given.append(kwargs["accepts"])

    monkeypatch.setattr(Placement, "place", place)
    monkeypatch.setattr(Placement, "place_spare", place_spare)
    await manager._place_for(entry)()
    await manager._spare_for(entry)()
    assert agent.asked == [("vllm", "m", "gpu"), ("vllm", "m", "gpu")]
    assert [accepts(dataclasses.replace(gpu(0), node="gpu-b")) for accepts in given] == [
        True, True]
    assert not given[0](gpu(0))


def test_a_local_agent_accepts_every_device():
    agent = LocalAgent({"nvidia": fake_probe([gpu(0)])}, FakeHost())
    assert agent.accepts("vllm", "m", "gpu") is None


def test_the_ram_is_the_seats_own_machines(tmp_path):
    agent = FakeAgent({"nvidia": [gpu(0)], "cpu": [_host("", 1000), _host("gpu-b", 32000)]})
    manager, _entry = _manager(tmp_path, agent)
    assert manager._host_ram_free(gpu(0)) == 1000
    assert manager._host_ram_free(dataclasses.replace(gpu(0), node="gpu-b")) == 32000
    assert manager._host_ram_free(dataclasses.replace(gpu(0), node="gpu-c")) is None
    assert ModelManager({}, agent_factory=lambda w: FakeAgent({"nvidia": [gpu(0)]})) \
        ._host_ram_free(gpu(0)) is None
