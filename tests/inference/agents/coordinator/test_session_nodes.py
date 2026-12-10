"""``AgentSession`` of a node: its devices are stamped with the node on every snapshot (whatever the
agent said), a place it is sent names the device without the node and a host-neutral launch,
and its runs have a target on its proxy; a session of this host's own agent is sent exactly what
0.13 sent, and has no target."""

from __future__ import annotations

import dataclasses

from omnia_infer.inference.agents import LoadOrder, ReplicaReport, ReplicaState
from omnia_infer.inference.agents.coordinator import AgentSession
from omnia_infer.inference.agents.messages import DeviceReport, SliceReport
from omnia_infer.inference.agents.protocol import (
    Installed,
    InstalledEngine,
    Registration,
    Report,
    Snapshot,
)
from omnia_infer.inference.engines import HostPaths, WorkerLaunch
from tests.helpers import gpu

PATHS = HostPaths("/srv/omnia", "/srv/omnia/models")
LAUNCH = WorkerLaunch(("/srv/omnia/engines/vllm/env/bin/python", "/srv/omnia/models/text/m"))
HELD = Installed((InstalledEngine("vllm", ("gpu",)),), ("m",))


class Routes:
    def __init__(self):
        self.asked = []

    def target(self, session, order):
        self.asked.append((session.node, order.replica_id))
        return ("target", session.node, order.replica_id)


def _snapshot(device, *, node=""):
    device = dataclasses.replace(device, node=node)
    return Snapshot((SliceReport("nvidia", (DeviceReport(device, device.eligibility(True)),)),),
                    (ReplicaReport("m#1", "m", ReplicaState.READY, device, generation=2),),
                    installed=HELD)


def _session(node="gpu-b", routes=None, snapshot=None):
    registration = Registration(node or "nvidia-0", snapshot=snapshot or _snapshot(gpu(0)),
                                data_url="https://gpu-b.example:8724" if node else "")
    return AgentSession(registration.agent_id, 7, registration, expires_at=10.0, node=node,
                        lease_seconds=5.0, data_token="t0k" if node else "", routes=routes,
                        paths=PATHS)


def test_a_nodes_devices_are_stamped_on_every_snapshot():
    session = _session()
    assert [d.device.id for d in session.devices("nvidia")] == ["gpu-b/nvidia:0"]
    assert session.running()[0].device.id == "gpu-b/nvidia:0"
    assert session.holds("gpu-b/nvidia:0") and not session.holds("nvidia:0")
    session.apply(Report("gpu-b", 7, snapshot=_snapshot(gpu(1), node="forged")), expires_at=20.0)
    assert [d.device.id for d in session.devices("nvidia")] == ["gpu-b/nvidia:1"]
    assert (session.data_url, session.data_token, session.reported_at) == (
        "https://gpu-b.example:8724", "t0k", 15.0)
    assert session.installed() == HELD


def test_a_local_session_keeps_its_ids_and_drops_a_node_it_is_sent():
    session = _session(node="", snapshot=_snapshot(gpu(0), node="forged"))
    assert [d.device.id for d in session.devices("nvidia")] == ["nvidia:0"]


async def test_a_place_to_a_node_names_the_bare_device_and_a_portable_launch():
    routes = Routes()
    session = _session(routes=routes)
    order = LoadOrder("m#1", dataclasses.replace(gpu(0), node="gpu-b"), model="m", generation=3)
    run = session.start(order, LAUNCH)
    [command] = await session.take(acked=0, wait=0)
    assert command.place.order.device == gpu(0) and command.place.order.replica_id == "m#1"
    assert command.place.launch.argv == ("${OMNIA_HOME}/engines/vllm/env/bin/python",
                                         "${OMNIA_MODELS}/text/m")
    assert run.order == order and run.target == ("target", "gpu-b", "m#1")


async def test_a_place_to_a_local_agent_is_what_0_13_sent():
    routes = Routes()
    session = _session(node="", routes=routes)
    order = LoadOrder("m#1", gpu(0), model="m", generation=3)
    run = session.start(order, LAUNCH)
    [command] = await session.take(acked=0, wait=0)
    assert (command.place.order, command.place.launch) == (order, LAUNCH)
    assert run.target is None and session.target_for(order) is None and routes.asked == []
