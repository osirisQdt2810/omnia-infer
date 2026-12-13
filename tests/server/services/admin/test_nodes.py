"""``NodeService``: one entry per node, live or lost, with its devices, replicas and holdings;
nothing without nodes."""

from __future__ import annotations

from omnia_infer.inference.agents import ReplicaReport, ReplicaState
from omnia_infer.inference.agents.coordinator import AgentDirectory
from omnia_infer.inference.agents.messages import DeviceReport, SliceReport
from omnia_infer.inference.agents.protocol import (
    Installed,
    InstalledEngine,
    Registration,
    Report,
    Snapshot,
)
from omnia_infer.server.services.admin import NodeService
from tests.helpers import gpu


class Clock:
    now = 50.0

    def __call__(self):
        return self.now


def test_without_nodes_there_is_nothing():
    assert NodeService(None).nodes() == []
    assert NodeService(AgentDirectory()).nodes() == []


def test_each_node_is_shown_with_what_it_has():
    clock = Clock()
    directory = AgentDirectory(clock=clock, epoch_start=10)
    held = Installed((InstalledEngine("vllm", ("gpu",)),), ("m",))
    devices = (DeviceReport(gpu(0, used=100), gpu(0).eligibility(True)),)
    lease = directory.register(Registration(
        "gpu-b", "0.14.0", 1, Snapshot((SliceReport("nvidia", devices),), installed=held),
        "https://gpu-b.example:8724", "linux/cuda"), node="gpu-b")
    directory.register(Registration("cpu"))
    clock.now += 1.5
    running = ReplicaReport("m#1", "m", ReplicaState.READY, gpu(0), generation=2)
    directory.report(Report("gpu-b", lease.epoch, snapshot=Snapshot(
        (SliceReport("nvidia", devices),), (running,), installed=held)), node="gpu-b")
    clock.now += 0.5
    [node] = NodeService(directory).nodes()
    assert node == {
        "node": "gpu-b", "state": "live", "lost_reason": None, "draining": False, "epoch": 10,
        "version": "0.14.0", "platform": "linux/cuda", "data_url": "https://gpu-b.example:8724",
        "report_age_seconds": 0.5,
        "devices": [{"id": "gpu-b/nvidia:0", "name": "A5000", "memory_total_mib": 24564,
                     "memory_used_mib": 100, "eligible": True,
                     "why": "this backend does not show who uses the device"}],
        "replicas": [{"id": "m#1", "model": "m", "generation": 2, "state": "ready"}],
        "engines": {"vllm": ["gpu"]}, "models": ["m"]}
    directory.lose("gpu-b", "unreachable")
    [node] = NodeService(directory).nodes()
    assert (node["state"], node["lost_reason"]) == ("lost", "unreachable")


def test_a_draining_node_says_so_until_it_is_gone():
    directory = AgentDirectory()
    devices = (DeviceReport(gpu(0), gpu(0).eligibility(True)),)
    lease = directory.register(Registration(
        "gpu-b", "1.0.0", 1, Snapshot((SliceReport("nvidia", devices),)),
        "https://gpu-b.example:8724", "linux/cuda"), node="gpu-b")
    directory.report(Report("gpu-b", lease.epoch, snapshot=Snapshot(
        (SliceReport("nvidia", devices),), draining=True)), node="gpu-b")
    [node] = NodeService(directory).nodes()
    assert node["draining"] is True and directory.node_rows()[0][4] is True
    directory.lose("gpu-b", "exited")
    [node] = NodeService(directory).nodes()
    assert node["draining"] is False
