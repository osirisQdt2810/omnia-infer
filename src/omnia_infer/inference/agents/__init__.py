"""Layer 2: the node-agent seam (§5): the coordinator decides, an agent does. Imports only
``core``, ``devices`` and ``inference.engines`` (and the client); it never imports serving or
the gateway.

    messages.py    DeviceReport, SliceReport, ReplicaState, ReplicaReport, LoadOrder, ReplicaLoad,
                   LoadSnapshot: what crosses the seam, plain values ``Codec`` carries (D10)
    node.py        NodeAgent (the ABC), UnknownReplica, ReplicaStartFailed, AgentLost,
                   PortTaken, NotForwarded: the coordinator's one door to a node
    supervisor.py  ReplicaTarget, ReplicaRun, ReplicaHost, ReplicaProcess, SupervisingAgent:
                   what every agent supervising replica processes shares
    local.py       LocalAgent: this machine as one in-process agent (phase 1)
    protocol.py    the agent protocol v1 (``omnia.agent.v1``): its messages, paths and wire
                   (written by ``core.wire.ProtoJson``)
    kv_relay.py    KvRun, KvKeyer, KvStream, KvRelay: an engine's KV events, keyed and relayed
                   as ``omnia.kv.v1`` (D25)
    coordinator/   the coordinator's side (phase 2): AgentDirectory, AgentSession, RemoteRun,
                   RemoteAgent, AgentFleet, AgentMetrics
    host/          an agent process's side: AgentRuntime, CoordinatorLink, ReplicaBook

The two sides never import each other (L14): they meet only on the wire.
"""

from omnia_infer.inference.agents.kv_relay import KvKeyer, KvRelay, KvRun, KvStream
from omnia_infer.inference.agents.local import LocalAgent
from omnia_infer.inference.agents.messages import (
    DeviceReport,
    LoadOrder,
    LoadSnapshot,
    ReplicaLoad,
    ReplicaReport,
    ReplicaState,
    SliceReport,
)
from omnia_infer.inference.agents.node import (
    AgentLost,
    NodeAgent,
    NotForwarded,
    PortTaken,
    ReplicaStartFailed,
    UnknownReplica,
)
from omnia_infer.inference.agents.supervisor import (
    ReplicaHost,
    ReplicaProcess,
    ReplicaRun,
    ReplicaTarget,
    SupervisingAgent,
)

__all__ = ["AgentLost", "DeviceReport", "KvKeyer", "KvRelay", "KvRun", "KvStream", "LoadOrder",
           "LoadSnapshot", "LocalAgent", "NodeAgent", "NotForwarded", "PortTaken", "ReplicaHost",
           "ReplicaLoad", "ReplicaProcess", "ReplicaReport", "ReplicaRun", "ReplicaStartFailed",
           "ReplicaState", "ReplicaTarget", "SliceReport", "SupervisingAgent", "UnknownReplica"]
