"""``SupervisingAgent``: the part every supervising agent shares. Where a load runs
(``_host_for``) reaches the replica only when it is elsewhere; the state mapping is the same for
every subclass; an unknown replica is refused."""

from __future__ import annotations

import pytest

from omnia_infer.core.contracts.agent.messages import LoadOrder, ReplicaState
from omnia_infer.core.contracts.agent.node import UnknownReplica
from omnia_infer.core.contracts.agent.supervising import SupervisingAgent
from tests.helpers import gpu

HOST = object()


class Replica:
    def __init__(self, replica_id="m#1"):
        self.replica_id, self.model_id, self.port, self.offload = replica_id, "m", 4100, 0.0
        self.generation, self.pid, self.launch_spec = 0, 0, None
        self.running = self.loading = False
        self.device = None
        self.loads: list[dict] = []

    def idle_seconds(self):
        return 1.0

    async def load(self, device, *, offload=0.0, launched=None, **where):
        self.loads.append(where)
        self.running, self.device, self.offload = True, device, offload
        self.generation, self.pid = self.generation + 1, 777
        if launched is not None:
            launched()

    async def unload(self, reason):
        self.running, self.device, self.pid = False, None, 0


class Agent(SupervisingAgent):
    def __init__(self, workers, host):
        super().__init__(workers, "test")
        self.host = host

    def slices(self):
        return ()

    def inventory(self, slice_name):
        raise KeyError(slice_name)

    async def engine_load(self):
        raise NotImplementedError

    def _host_for(self, order):
        return self.host


@pytest.mark.parametrize("host, passed", [(HOST, [{"host": HOST}]), (None, [{}])])
async def test_the_host_reaches_the_replica_only_when_there_is_one(host, passed):
    replica = Replica()
    report = await Agent(lambda: [replica], host).load(LoadOrder("m#1", gpu(0), 0.5))
    assert replica.loads == passed
    assert (report.state, report.offload, report.generation, report.pid) == (
        ReplicaState.READY, 0.5, 1, 777)


async def test_an_unknown_replica_is_refused():
    with pytest.raises(UnknownReplica, match="nobody#9"):
        await Agent(lambda: [], HOST).load(LoadOrder("nobody#9", gpu(0)))


def test_the_state_mapping_is_shared():
    replica = Replica()
    agent = Agent(lambda: [replica], HOST)
    assert agent.replicas()[0].state is ReplicaState.STOPPED
    replica.running, replica.loading = True, True
    assert agent.replicas()[0].state is ReplicaState.STARTING
    replica.loading = False
    assert agent.replicas()[0].state is ReplicaState.READY
    agent.drain("m#1")
    assert agent.replicas()[0].state is ReplicaState.DRAINING
    agent.undrain("m#1")
    assert agent.replicas()[0].state is ReplicaState.READY


async def test_unload_clears_the_drain_mark_and_ignores_an_unknown_id():
    replica = Replica()
    agent = Agent(lambda: [replica], HOST)
    await agent.load(LoadOrder("m#1", gpu(0)))
    agent.drain("m#1")
    await agent.unload("m#1", "asked")
    await agent.unload("nobody#9", "asked")
    replica.running = True
    assert agent.replicas()[0].state is ReplicaState.READY


def test_kv_runs_are_the_ready_replicas_whose_engine_publishes_kv_events():
    import dataclasses

    from omnia_infer.core.contracts.engine.launch import WorkerLaunch
    from omnia_infer.core.contracts.kv.source import EngineKvEvents

    source = EngineKvEvents("tcp://127.0.0.1:41874", "vllm", "", "/tokenize")
    ready, starting, plain, stopped = Replica("a#1"), Replica("b#1"), Replica("c#1"), \
        Replica("d#1")
    for replica in (ready, starting, plain, stopped):
        replica.running, replica.generation = True, 3
        replica.launch_spec = WorkerLaunch(("x",), kv_events=source)
    starting.loading = True
    plain.launch_spec = dataclasses.replace(plain.launch_spec, kv_events=None)
    stopped.running = False
    [run] = Agent(lambda: [ready, starting, plain, stopped], None).kv_runs()
    assert (run.replica_id, run.generation, run.model, run.source) == ("a#1", 3, "m", source)
    assert run.key == "a#1/3"
