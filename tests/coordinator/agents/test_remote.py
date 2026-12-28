"""``RemoteAgent``: its declared slices; its inventory, the live agents' devices in index order
(a lost one's left out); a load run on the agent holding the seat's device, or ``AgentLost``;
and the engines' loads from the agents' last reports."""

from __future__ import annotations

import dataclasses

import pytest

from omnia_infer.coordinator.agents import AgentDirectory, RemoteAgent
from omnia_infer.core.contracts.agent.messages import (
    DeviceReport,
    LoadOrder,
    ReplicaLoad,
    ReplicaReport,
    ReplicaState,
    SliceReport,
)
from omnia_infer.core.contracts.agent.node import AgentLost
from omnia_infer.core.contracts.agent.protocol import (
    Installed,
    InstalledEngine,
    Registration,
    Report,
    Snapshot,
)
from omnia_infer.core.contracts.engine.gauges import EngineLoad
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

    async def load(self, host, device, *, offload=0.0, launched=None):
        self.hosts.append(host)
        self.running, self.device = True, device

    async def unload(self, reason):
        self.running, self.device = False, None


def test_its_slices_are_the_declared_ones_even_with_no_agent():
    agent = RemoteAgent(AgentDirectory(), slices=("nvidia", "cpu"), processes=tuple)
    assert agent.slices() == ("nvidia", "cpu")
    assert agent.inventory("nvidia").devices == ()


def test_the_inventory_joins_the_live_agents_in_index_order():
    directory = AgentDirectory()
    _register(directory, "nvidia-2", gpu(2))
    _register(directory, "nvidia-0", gpu(0))
    _register(directory, "cpu", gpu(0, backend="cpu"), slice_name="cpu")
    agent = RemoteAgent(directory, slices=("nvidia", "cpu"), processes=tuple)
    assert [d.device.id for d in agent.inventory("nvidia").devices] == ["nvidia:0", "nvidia:2"]
    directory.lose("nvidia-0", "exited")
    assert [d.device.id for d in agent.inventory("nvidia").devices] == ["nvidia:2"]
    assert [d.device.id for d in agent.inventory("cpu").devices] == ["cpu:0"]


def test_an_undeclared_slice_is_a_key_error():
    with pytest.raises(KeyError):
        RemoteAgent(AgentDirectory(), slices=("nvidia",), processes=tuple).inventory("rocm")


async def test_a_load_runs_on_the_agent_holding_its_device():
    directory = AgentDirectory()
    _register(directory, "nvidia-0", gpu(0))
    _register(directory, "nvidia-1", gpu(1))
    replica = Replica()
    agent = RemoteAgent(directory, slices=("nvidia",), processes=lambda: [replica])
    await agent.load(LoadOrder("m#1", gpu(1)))
    assert replica.hosts == [directory.session("nvidia-1")]


async def test_a_load_with_no_live_agent_for_its_device_is_agent_lost():
    directory = AgentDirectory()
    _register(directory, "nvidia-0", gpu(0))
    directory.lose("nvidia-0", "lease")
    agent = RemoteAgent(directory, slices=("nvidia",), processes=lambda: [Replica()])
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
    agent = RemoteAgent(directory, slices=("nvidia",), processes=lambda: [a, b, c],
                        agent_id="remote")
    snapshot = await agent.engine_load()
    assert snapshot.agent_id == "remote"
    assert [(r.replica_id, r.load) for r in snapshot.replicas] == [
        ("a#1", EngineLoad()), ("b#2", EngineLoad(3, 1, 0.5))]
    assert agent.last_loads() == {"b#2": EngineLoad(3, 1, 0.5)}


def test_its_replicas_are_the_coordinators_handles():
    replica = Replica()
    replica.running = True
    [report] = RemoteAgent(AgentDirectory(), slices=(), processes=lambda: [replica]).replicas()
    assert report == ReplicaReport("m#1", "m", ReplicaState.READY)


def _node(directory, node, *devices, engines=(), models=()):
    reports = tuple(DeviceReport(d, d.eligibility(True)) for d in devices)
    held = Installed(tuple(InstalledEngine(e, ("gpu",)) for e in engines), tuple(models))
    return directory.register(Registration(
        node, "test", snapshot=Snapshot((SliceReport("nvidia", reports),), installed=held),
        data_url=f"http://127.0.0.1:{9000 + len(node)}"), node=node)


def test_the_inventory_is_this_hosts_then_each_nodes_by_index():
    directory = AgentDirectory()
    _node(directory, "gpu-b", gpu(1), gpu(0))
    _register(directory, "nvidia-3", gpu(3))
    _node(directory, "gpu-a", gpu(2))
    agent = RemoteAgent(directory, slices=("nvidia",), processes=tuple)
    assert [d.device.id for d in agent.inventory("nvidia").devices] == [
        "nvidia:3", "gpu-a/nvidia:2", "gpu-b/nvidia:0", "gpu-b/nvidia:1"]


def test_a_node_accepts_a_model_only_with_its_engine_and_weights():
    directory = AgentDirectory()
    _register(directory, "nvidia-0", gpu(0))
    _node(directory, "gpu-b", gpu(0), engines=("vllm",), models=("m",))
    _node(directory, "gpu-c", gpu(0), engines=("vllm",))
    agent = RemoteAgent(directory, slices=("nvidia",), processes=tuple)
    accepts = agent.accepts("vllm", "m", "gpu")
    devices = {d.device.id: accepts(d.device) for d in agent.inventory("nvidia").devices}
    assert devices == {"nvidia:0": True, "gpu-b/nvidia:0": True, "gpu-c/nvidia:0": False}
    assert not agent.accepts("vllm", "m", "cpu")(agent.inventory("nvidia").devices[1].device)
    assert agent.holds("vllm", "gpu", "m") and not agent.holds("vllm", "cpu", "m")
    assert not agent.holds("vllm", "gpu", "x")
    directory.lose("gpu-b", "lease")
    assert not accepts(dataclasses.replace(gpu(0), node="gpu-b"))
    assert not agent.holds("vllm", "gpu", "m")


def test_the_engine_on_one_node_and_the_weights_on_another_hold_nothing():
    directory = AgentDirectory()
    _node(directory, "gpu-b", gpu(0), engines=("vllm",))
    _node(directory, "gpu-c", gpu(0), models=("m",))
    agent = RemoteAgent(directory, slices=("nvidia",), processes=tuple)
    assert not agent.holds("vllm", "gpu", "m")
    accepts = agent.accepts("vllm", "m", "gpu")
    assert not any(accepts(d.device) for d in agent.inventory("nvidia").devices)


def test_this_hosts_devices_only_when_this_host_holds_the_model():
    directory = AgentDirectory()
    _register(directory, "nvidia-0", gpu(0))
    _node(directory, "gpu-b", gpu(0), engines=("vllm",), models=("m",))
    held_here = set()
    agent = RemoteAgent(directory, slices=("nvidia",), processes=tuple,
                        local_holds=lambda engine, mode, model: model in held_here)
    devices = [d.device for d in agent.inventory("nvidia").devices]
    assert [agent.accepts("vllm", "m", "gpu")(d) for d in devices] == [False, True]
    held_here.add("m")
    assert [agent.accepts("vllm", "m", "gpu")(d) for d in devices] == [True, True]


async def test_a_load_on_a_nodes_device_runs_on_that_node():
    directory = AgentDirectory()
    _register(directory, "nvidia-0", gpu(0))
    _node(directory, "gpu-b", gpu(0))
    replica = Replica()
    agent = RemoteAgent(directory, slices=("nvidia",), processes=lambda: [replica])
    await agent.load(LoadOrder("m#1", dataclasses.replace(gpu(0), node="gpu-b")))
    assert replica.hosts == [directory.session("gpu-b")]


def test_an_engine_run_from_this_hosts_own_binary_stays_here():
    directory = AgentDirectory()
    _register(directory, "nvidia-0", gpu(0))
    _node(directory, "gpu-b", gpu(0), engines=("llamacpp",), models=("m",))
    agent = RemoteAgent(directory, slices=("nvidia",), processes=tuple,
                        local_only=lambda engine: engine == "llamacpp")
    accepts = agent.accepts("llamacpp", "m", "gpu")
    assert [accepts(d.device) for d in agent.inventory("nvidia").devices] == [True, False]
    assert not agent.holds("llamacpp", "gpu", "m")


def test_a_nodes_slice_outside_its_slices_is_never_offered_but_still_reports_its_ram():
    directory = AgentDirectory()
    host_b = dataclasses.replace(gpu(0, backend="cpu", total=64000, used=63000))
    reports = (SliceReport("nvidia", (DeviceReport(gpu(0), gpu(0).eligibility(True)),)),
               SliceReport("cpu", (DeviceReport(host_b, host_b.eligibility(True)),)))
    directory.register(Registration("gpu-b", "test", snapshot=Snapshot(reports),
                                    data_url="http://127.0.0.1:9"), node="gpu-b")
    local_cpu = gpu(0, backend="cpu", total=64000, used=32000)
    _register(directory, "cpu", local_cpu, slice_name="cpu")
    agent = RemoteAgent(directory, slices=("nvidia", "cpu"), processes=tuple,
                        node_slices=("nvidia",))
    assert [d.device.id for d in agent.inventory("cpu").devices] == ["cpu:0"]
    assert [d.device.id for d in agent.inventory("nvidia").devices] == ["gpu-b/nvidia:0"]
    on_b = dataclasses.replace(gpu(0), node="gpu-b")
    assert agent.host_ram_free(on_b) == 1000 and agent.host_ram_free(gpu(3)) == 32000
    assert agent.host_ram_free(dataclasses.replace(gpu(0), node="gpu-c")) is None


def test_a_draining_agents_devices_take_nothing_and_are_named_as_draining():
    """1.0: an agent told to stop says ``draining`` in its snapshot: nothing is placed on its
    devices (this host's or a node's), and they are named for the pools to retire."""
    directory = AgentDirectory()
    _register(directory, "nvidia-0", gpu(0))
    _node(directory, "gpu-b", gpu(0), engines=("vllm",), models=("m",))
    session = directory.session("gpu-b")
    agent = RemoteAgent(directory, slices=("nvidia",), processes=tuple)
    assert agent.draining() == frozenset() and not session.draining
    early = agent.accepts("vllm", "m", "gpu")  # a placement waiting its turn: read when it runs
    reports = (SliceReport("nvidia", (DeviceReport(gpu(0), gpu(0).eligibility(True)),)),)
    directory.report(Report("gpu-b", session.epoch, (), Snapshot(
        reports, installed=session.installed(), draining=True)), node="gpu-b")
    assert session.draining and agent.draining() == frozenset({"gpu-b/nvidia:0"})
    assert [early(d.device) for d in agent.inventory("nvidia").devices] == [True, False]
    accepts = agent.accepts("vllm", "m", "gpu")
    assert [accepts(d.device) for d in agent.inventory("nvidia").devices] == [True, False]
    directory.lose("gpu-b", "exited")
    assert not session.draining and agent.draining() == frozenset()
