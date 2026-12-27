"""``LocalAgent``'s reports carry each run's generation and process id, and its loads start a
replica in place: no host is passed to it."""

from __future__ import annotations

from omnia_infer.inference.agents.local.in_process import LocalAgent
from omnia_infer.inference.agents.messages import LoadOrder, ReplicaState
from omnia_infer.inference.serving.replicas.worker import Worker
from tests.helpers import FakeWorkers, gpu


async def test_a_report_carries_the_generation_and_pid(monkeypatch, tmp_path):
    FakeWorkers(monkeypatch)
    worker = Worker("m", lambda port, device, offload: None, 0, tmp_path)
    agent = LocalAgent({}, workers=lambda: [worker])
    [stopped] = agent.replicas()
    assert (stopped.generation, stopped.pid) == (0, 0)
    report = await agent.load(LoadOrder(worker.replica_id, gpu(0)))
    assert report.state is ReplicaState.READY and report.generation == 1
    assert report.pid == worker.pid


async def test_no_host_is_passed_to_an_in_process_replica():
    seen = []

    class Replica:
        replica_id, model_id, port, offload, generation, pid = "m#1", "m", 0, 0.0, 4, 99
        launch_spec, running, loading, device = None, False, False, None

        def idle_seconds(self):
            return 0.0

        async def load(self, device, *, offload=0.0, launched=None):
            seen.append(device)
            self.running, self.device = True, device

    report = await LocalAgent({}, workers=lambda: [Replica()]).load(LoadOrder("m#1", gpu(0)))
    assert seen == [gpu(0)] and (report.generation, report.pid) == (4, 99)
