"""``RemoteAgent``: its declared slices; its inventory, the live agents' devices in index order
(a lost one's left out); a load run on the agent holding the seat's device, or ``AgentLost``;
and the engines' loads from the agents' last reports."""

from __future__ import annotations

import pytest

from omnia_infer.inference.agents import AgentLost, LoadOrder, ReplicaReport, ReplicaState
from omnia_infer.inference.agents.coordinator import AgentDirectory, RemoteAgent
from omnia_infer.inference.agents.messages import DeviceReport, ReplicaLoad, SliceReport
from omnia_infer.inference.agents.protocol import Registration, Report, Snapshot
from omnia_infer.inference.engines import EngineLoad
from tests.helpers import gpu


def _register(directory, agent_id, *devices, slice_name="nvidia", loads=()):
    reports = tuple(DeviceReport(d, d.eligibility(True)) for d in devices)
    return directory.register(Registration(agent_id, snapshot=Snapshot(
        (SliceReport(slice_name, reports),), loads=tuple(loads))))


class Replica:
    def __init__(self, replica_id="m#1"):
        self.replica_id, self.model_id, self.port, self.offload = replica_id, "m", 0, 0.0
        self.generation, self.pid, self.launch_spec = 0, 0, None
        self.running = self.loading = False
        self.device = None
        self.hosts = []

    def idle_seconds(self):
        return 0.0

    async def load(self, device, *, offload=0.0, launched=None, host=None):
        self.hosts.append(host)
        self.running, self.device = True, device

    async def unload(self, reason):
        self.running, self.device = False, None


def test_its_slices_are_the_declared_ones_even_with_no_agent():
    agent = RemoteAgent(AgentDirectory(), slices=("nvidia", "cpu"), workers=tuple)
    assert agent.slices() == ("nvidia", "cpu")
    assert agent.inventory("nvidia").devices == ()


def test_the_inventory_joins_the_live_agents_in_index_order():
    directory = AgentDirectory()
    _register(directory, "nvidia-2", gpu(2))
    _register(directory, "nvidia-0", gpu(0))
    _register(directory, "cpu", gpu(0, backend="cpu"), slice_name="cpu")
    agent = RemoteAgent(directory, slices=("nvidia", "cpu"), workers=tuple)
    assert [d.device.id for d in agent.inventory("nvidia").devices] == ["nvidia:0", "nvidia:2"]
    directory.lose("nvidia-0", "exited")
    assert [d.device.id for d in agent.inventory("nvidia").devices] == ["nvidia:2"]
    assert [d.device.id for d in agent.inventory("cpu").devices] == ["cpu:0"]


def test_an_undeclared_slice_is_a_key_error():
    with pytest.raises(KeyError):
        RemoteAgent(AgentDirectory(), slices=("nvidia",), workers=tuple).inventory("rocm")


async def test_a_load_runs_on_the_agent_holding_its_device():
    directory = AgentDirectory()
    _register(directory, "nvidia-0", gpu(0))
    _register(directory, "nvidia-1", gpu(1))
    replica = Replica()
    agent = RemoteAgent(directory, slices=("nvidia",), workers=lambda: [replica])
    await agent.load(LoadOrder("m#1", gpu(1)))
    assert replica.hosts == [directory.session("nvidia-1")]


async def test_a_load_with_no_live_agent_for_its_device_is_agent_lost():
    directory = AgentDirectory()
    _register(directory, "nvidia-0", gpu(0))
    directory.lose("nvidia-0", "lease")
    agent = RemoteAgent(directory, slices=("nvidia",), workers=lambda: [Replica()])
    with pytest.raises(AgentLost, match="nvidia:0"):
        await agent.load(LoadOrder("m#1", gpu(0)))


async def test_engine_load_merges_the_agents_last_reported_loads():
    directory = AgentDirectory()
    _register(directory, "nvidia-0", gpu(0))
    lease = _register(directory, "nvidia-1", gpu(1))
    directory.report(Report("nvidia-1", lease.epoch, snapshot=Snapshot(
        loads=(ReplicaLoad("b#2", "m", EngineLoad(3, 1, 0.5)),))))
    a, b, c = Replica("a#1"), Replica("b#2"), Replica("c#3")
    a.running = b.running = True
    agent = RemoteAgent(directory, slices=("nvidia",), workers=lambda: [a, b, c],
                        agent_id="remote")
    snapshot = await agent.engine_load()
    assert snapshot.agent_id == "remote"
    assert [(r.replica_id, r.load) for r in snapshot.replicas] == [
        ("a#1", EngineLoad()), ("b#2", EngineLoad(3, 1, 0.5))]


def test_its_replicas_are_the_coordinators_handles():
    replica = Replica()
    replica.running = True
    [report] = RemoteAgent(AgentDirectory(), slices=(), workers=lambda: [replica]).replicas()
    assert report == ReplicaReport("m#1", "m", ReplicaState.READY)
