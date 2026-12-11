"""The coordinator's side of the agent protocol (§5.5, phase 2): the agent processes of this
host, as one ``NodeAgent``. Never imports ``host/`` (L14): the two sides meet on the wire.

    session.py    AgentSession: one registration of one agent (lease, snapshot, outbox, runs)
    run.py        RemoteRun: one run of a replica on an agent, driven by its events
    directory.py  AgentDirectory: every agent by id; register, report, commands, losses;
                  AgentRefused, NodeTerms (what a node must share); AgentMetrics: the agent
                  and node families of /metrics
    remote.py     RemoteAgent: the live agents' devices and replicas as one NodeAgent
    fleet.py      AgentSpec, AgentFleet: the agent processes serve starts, watches and stops
    dataplane.py  NodeRoutes, NodeTarget: requests to a node's replicas, through its proxy
"""

from omnia_infer.inference.agents.coordinator.dataplane import NodeRoutes, NodeTarget
from omnia_infer.inference.agents.coordinator.directory import (
    AgentDirectory,
    AgentMetrics,
    AgentRefused,
    NodeTerms,
)
from omnia_infer.inference.agents.coordinator.fleet import AgentFleet, AgentSpec
from omnia_infer.inference.agents.coordinator.remote import RemoteAgent
from omnia_infer.inference.agents.coordinator.run import RemoteRun
from omnia_infer.inference.agents.coordinator.session import AgentSession

__all__ = ["AgentDirectory", "AgentFleet", "AgentMetrics", "AgentRefused", "AgentSession",
           "AgentSpec", "NodeRoutes", "NodeTarget", "NodeTerms", "RemoteAgent", "RemoteRun"]
