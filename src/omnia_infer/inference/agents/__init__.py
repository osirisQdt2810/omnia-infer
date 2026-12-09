"""Layer 2: the node-agent seam (§5): the coordinator decides, an agent does. Imports only
``core``, ``devices`` and ``inference.engines`` (and the client); it never imports serving or
the gateway.

    messages.py  DeviceReport, SliceReport, ReplicaState, ReplicaReport, LoadOrder, ReplicaLoad,
                 LoadSnapshot: what crosses the seam, plain values ``Codec`` carries (D10)
    node.py      NodeAgent (the ABC), UnknownReplica: the coordinator's one door to a node
    local.py     LocalAgent, ReplicaProcess: this machine as one in-process agent (phase 1)
"""

from omnia_infer.inference.agents.local import LocalAgent, ReplicaProcess
from omnia_infer.inference.agents.messages import (
    DeviceReport,
    LoadOrder,
    LoadSnapshot,
    ReplicaLoad,
    ReplicaReport,
    ReplicaState,
    SliceReport,
)
from omnia_infer.inference.agents.node import NodeAgent, UnknownReplica

__all__ = ["DeviceReport", "LoadOrder", "LoadSnapshot", "LocalAgent", "NodeAgent",
           "ReplicaLoad", "ReplicaProcess", "ReplicaReport", "ReplicaState", "SliceReport",
           "UnknownReplica"]
