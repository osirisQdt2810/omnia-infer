"""The coordinator's side of the agent protocol (§5.5, phase 2): the agent processes of this
host, as one ``NodeAgent``. Never imports ``host/`` (L14): the two sides meet on the wire.

    session.py    AgentSession: one registration of one agent (lease, snapshot, outbox, runs)
    run.py        RemoteRun: one run of a replica on an agent, driven by its events
    directory.py  AgentDirectory: every agent by id; register, report, commands, losses;
                  AgentRefused, NodeTerms (what a node must share); AgentMetrics: the agent and node
                  families of /metrics
    remote.py     RemoteAgent: the live agents' devices and replicas as one NodeAgent
    fleet.py      AgentSpec, AgentFleet: the agent processes serve starts, watches and stops
    dataplane.py  NodeRoutes, NodeTarget: requests to a node's replicas, through its proxy
    listener/     The port on which agents call the coordinator.
"""

from omnia_infer.coordinator.agents.directory import (
    AgentDirectory,
    AgentMetrics,
    AgentRefused,
    NodeTerms,
)
from omnia_infer.coordinator.agents.fleet import AgentFleet, AgentSpec
from omnia_infer.coordinator.agents.remote import RemoteAgent
from omnia_infer.coordinator.agents.sessions.dataplane import NodeRoutes, NodeTarget
from omnia_infer.coordinator.agents.sessions.run import RemoteRun
from omnia_infer.coordinator.agents.sessions.session import AgentSession

__all__ = ["AgentDirectory", "AgentFleet", "AgentMetrics", "AgentRefused", "AgentSession",
           "AgentSpec", "NodeRoutes", "NodeTarget", "NodeTerms", "RemoteAgent", "RemoteRun"]
