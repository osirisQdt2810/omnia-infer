"""``Replica`` loaded on an agent process: ``launched`` between ``SPAWNED`` and ``READY``, a fresh
port and the next generation for each run, the agent's failures raised as the coordinator's
refusals and metered, an unload sent as ``unload`` and waited for, at once when the agent was
lost, ``ended``, and ``ready`` bounded by the startup timeout."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.agents import AgentSession
from omnia_infer.coordinator.metrics import ServingMetrics
from omnia_infer.coordinator.replicas.replica import Replica
from omnia_infer.core.contracts.admission.refusals import InsufficientMemory
from omnia_infer.core.contracts.agent.node import AgentLost, ReplicaStartFailed
from omnia_infer.core.contracts.agent.protocol import (
    AgentEvent,
    EventKind,
    ReasonCode,
    Registration,
    Report,
)
from omnia_infer.core.contracts.agent.supervising import ReplicaRun
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.telemetry import MetricRegistry
from tests.helpers import gpu, until


class Host:
    """An agent session whose events a test feeds by hand."""

    def __init__(self):
        self.session = AgentSession("nvidia-0", 1, Registration("nvidia-0"), expires_at=0.0)
        self.orders = []

    def start(self, order, launch):
        self.orders.append((order, launch))
        return self.session.start(order, launch)

    def event(self, kind, **fields):
        order = self.orders[-1][0]
        self.session.apply(Report(events=(AgentEvent(kind, order.replica_id, order.generation,
                                                     **fields),)), expires_at=0.0)


def _unloads(host):
    return [c for c in host.session._outbox if c.kind == "unload"]


def _replica(tmp_path, registry=None):
    meter = ServingMetrics(registry).for_ref(ModelRef("m", Mode.GPU)) if registry else None
    return Replica("m", lambda port, device, offload: WorkerLaunch(argv=("engine", str(port))),
                  meter)


async def _loading(replica, host, launched=None):
    task = asyncio.ensure_future(replica.load(host, gpu(0), offload=0.1, launched=launched))
    await until(lambda: host.orders)
    return task


async def test_launched_comes_after_spawned_and_before_ready(tmp_path):
    host, replica, launched = Host(), _replica(tmp_path), []
    task = await _loading(replica, host, launched=lambda: launched.append(replica.loading))
    order, launch = host.orders[0]
    assert (order.replica_id, order.model, order.generation, order.offload) == (
        replica.replica_id, "m", 1, 0.1)
    assert order.port == replica.port and launch.argv == ("engine", str(replica.port))
    assert replica.running and replica.device == gpu(0), "it counts on its device at once"
    await asyncio.sleep(0.01)
    assert launched == []
    host.event(EventKind.SPAWNED, pid=4242)
    await until(lambda: launched)
    assert not task.done() and replica.pid == 4242
    host.event(EventKind.READY)
    await asyncio.wait_for(task, 1.0)
    assert replica.running and not replica.loading


async def test_each_run_has_a_fresh_port_and_the_next_generation(tmp_path):
    host, replica = Host(), _replica(tmp_path)
    ports = []
    for generation in (1, 2):
        task = await _loading(replica, host)
        host.event(EventKind.READY)
        await task
        ports.append(replica.port)
        assert replica.generation == generation == host.orders[-1][0].generation
        unloading = asyncio.ensure_future(replica.unload("again"))
        await until(lambda: _unloads(host))
        host.event(EventKind.STOPPED)
        await asyncio.wait_for(unloading, 1.0)
        host.orders.clear()
        host.session._outbox.clear()
    assert ports[0] != ports[1]


@pytest.mark.parametrize("code, refusal, outcome", [
    (ReasonCode.INSUFFICIENT_MEMORY, InsufficientMemory, "out_of_memory"),
    (ReasonCode.START_FAILED, ReplicaStartFailed, "failed"),
])
async def test_a_failure_is_raised_as_its_refusal_and_metered(tmp_path, code, refusal,
                                                               outcome):
    registry = MetricRegistry()
    host, replica = Host(), _replica(tmp_path, registry)
    task = await _loading(replica, host)
    host.event(EventKind.FAILED, reason_code=code, detail="no")
    with pytest.raises(refusal):
        await task
    assert not replica.running and not replica.ended
    assert f'outcome="{outcome}"' in registry.render()


async def test_an_unload_is_sent_and_waited_for(tmp_path):
    host, replica = Host(), _replica(tmp_path)
    task = await _loading(replica, host)
    host.event(EventKind.READY)
    await task
    unloading = asyncio.ensure_future(replica.unload("idle"))
    await until(lambda: _unloads(host))
    [command] = _unloads(host)
    assert (command.kind, command.unload.generation) == ("unload", 1)
    assert not unloading.done()
    host.event(EventKind.STOPPED)
    await asyncio.wait_for(unloading, 1.0)
    assert not replica.running and replica.pid == 0


async def test_once_its_agent_is_lost_it_has_ended_and_unloads_at_once(tmp_path):
    host, replica = Host(), _replica(tmp_path)
    task = await _loading(replica, host)
    host.event(EventKind.READY)
    await task
    host.session.lose("exited")
    assert replica.ended and not replica.running
    await asyncio.wait_for(replica.unload("gone"), 2.0)
    assert not replica.ended and _unloads(host) == []


async def test_a_start_whose_agent_is_lost_raises_agent_lost(tmp_path):
    host, replica = Host(), _replica(tmp_path)
    task = await _loading(replica, host)
    host.event(EventKind.SPAWNED, pid=1)
    host.session.lose("lease")
    with pytest.raises(AgentLost):
        await task


async def test_ready_is_bounded_by_the_startup_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(Replica, "startup_timeout_seconds", 0.05)
    monkeypatch.setattr(ReplicaRun, "shutdown_grace_seconds", 0.05)
    monkeypatch.setattr(ReplicaRun, "kill_wait_seconds", 0.05)
    host, replica = Host(), _replica(tmp_path)
    task = await _loading(replica, host)
    host.event(EventKind.SPAWNED, pid=1)
    with pytest.raises(ReplicaStartFailed, match="did not become ready"):
        await task
    assert len(_unloads(host)) == 1, "the run it gave up on is told to stop"
