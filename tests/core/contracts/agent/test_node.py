"""``NodeAgent``'s contract: its surface, and what every agent promises, run over each
implementation (``RemoteAgent`` joins this suite in 0.13)."""

from __future__ import annotations

import pytest

from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.coordinator.replicas.replica import Replica
from omnia_infer.core.contracts.agent.messages import (
    DeviceReport,
    LoadOrder,
    LoadSnapshot,
    ReplicaReport,
    ReplicaState,
    SliceReport,
)
from omnia_infer.core.contracts.agent.node import NodeAgent, UnknownReplica
from tests.fakes.agent import FakeAgent
from tests.fakes.runs import FakeHost
from tests.helpers import fake_probe, gpu

CARD = gpu(0)


def test_the_contract_is_exactly_its_reads_and_commands():
    assert NodeAgent.__abstractmethods__ == {
        "agent_id", "slices", "inventory", "replicas", "engine_load", "load", "unload",
        "drain", "undrain"}


def test_an_agent_that_keeps_no_loads_has_none_to_give(agent):
    agent, _replica_id = agent
    assert agent.last_loads() == {}


def _local():
    replica = Replica("m", lambda port, device, offload: None)
    agent = LocalAgent({"nvidia": fake_probe([CARD])}, FakeHost(), processes=lambda: [replica])
    return agent, replica.replica_id


def _fake():
    return FakeAgent({"nvidia": [CARD]}, [ReplicaReport("m#1", "m", ReplicaState.STOPPED)]), "m#1"


@pytest.fixture(params=[_local, _fake], ids=["LocalAgent", "FakeAgent"])
def agent(request):
    return request.param()


async def test_reads_return_the_declared_values(agent):
    agent, replica_id = agent
    assert agent.slices() == ("nvidia",)
    inventory = agent.inventory("nvidia")
    assert isinstance(inventory, SliceReport) and inventory.name == "nvidia"
    assert [type(d) for d in inventory.devices] == [DeviceReport]
    assert inventory.devices[0].device.id == "nvidia:0"
    assert inventory.devices[0].eligibility.eligible is True
    [report] = agent.replicas()
    assert isinstance(report, ReplicaReport) and report.replica_id == replica_id
    assert report.state is ReplicaState.STOPPED and report.device is None
    snapshot = await agent.engine_load()
    assert isinstance(snapshot, LoadSnapshot) and snapshot.agent_id == agent.agent_id
    assert snapshot.replicas == ()


def test_an_unknown_slice_is_a_key_error(agent):
    agent, _replica_id = agent
    with pytest.raises(KeyError):
        agent.inventory("rocm")


async def test_load_starts_the_replica_and_says_launched_first(agent):
    agent, replica_id = agent
    launched = []
    report = await agent.load(LoadOrder(replica_id, CARD, 0.25),
                              launched=lambda: launched.append(True))
    assert launched == [True]
    assert (report.state, report.device, report.offload) == (ReplicaState.READY, CARD, 0.25)
    [ready] = (await agent.engine_load()).replicas
    assert ready.replica_id == replica_id


async def test_loading_an_unknown_replica_raises(agent):
    agent, _replica_id = agent
    with pytest.raises(UnknownReplica):
        await agent.load(LoadOrder("nobody#9", CARD))


async def test_unloading_an_unknown_replica_does_nothing(agent):
    agent, replica_id = agent
    await agent.unload("nobody#9", "asked")
    assert [r.replica_id for r in agent.replicas()] == [replica_id]


async def test_unload_is_idempotent(agent):
    agent, replica_id = agent
    await agent.load(LoadOrder(replica_id, CARD))
    await agent.unload(replica_id, "asked")
    await agent.unload(replica_id, "asked")
    assert agent.replicas()[0].state is ReplicaState.STOPPED


async def test_drain_and_undrain_are_idempotent(agent):
    agent, replica_id = agent
    await agent.load(LoadOrder(replica_id, CARD))
    agent.drain(replica_id)
    agent.drain(replica_id)
    assert agent.replicas()[0].state is ReplicaState.DRAINING
    agent.undrain(replica_id)
    agent.undrain(replica_id)
    assert agent.replicas()[0].state is ReplicaState.READY
