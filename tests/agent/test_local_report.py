"""``LocalAgent``'s reports carry each run's generation and process id, and a load runs on its
own host."""

from __future__ import annotations

from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.coordinator.replicas.replica import Worker
from omnia_infer.core.contracts.agent.messages import LoadOrder, ReplicaState
from tests.fakes.runs import FakeHost
from tests.helpers import gpu


async def test_a_report_carries_the_generation_and_pid():
    worker = Worker("m", lambda port, device, offload: None)
    agent = LocalAgent({}, FakeHost(), workers=lambda: [worker])
    [stopped] = agent.replicas()
    assert (stopped.generation, stopped.pid) == (0, 0)
    report = await agent.load(LoadOrder(worker.replica_id, gpu(0)))
    assert report.state is ReplicaState.READY and report.generation == 1
    assert report.pid == worker.pid


async def test_a_replica_is_loaded_on_this_machine_s_host():
    seen, here = [], FakeHost()

    class Replica:
        replica_id, model_id, port, offload, generation, pid = "m#1", "m", 0, 0.0, 4, 99
        launch_spec, running, loading, device = None, False, False, None

        def idle_seconds(self):
            return 0.0

        async def load(self, host, device, *, offload=0.0, launched=None):
            seen.append((host, device))
            self.running, self.device = True, device

    report = await LocalAgent({}, here, workers=lambda: [Replica()]).load(
        LoadOrder("m#1", gpu(0)))
    assert seen == [(here, gpu(0))] and (report.generation, report.pid) == (4, 99)
