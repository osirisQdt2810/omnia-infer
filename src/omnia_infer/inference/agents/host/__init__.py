"""An agent process's side of the agent protocol (``omnia-infer agent``): it dials the
coordinator, reports, and carries out its commands on its own ``LocalAgent``. Never imports
``coordinator/`` (L14): the two sides meet on the wire.

    runtime.py  AgentRuntime: register, the ordered report stream, the command long-poll
    link.py     CoordinatorLink, LinkDown, LinkRefused: the HTTP calls to the coordinator
    book.py     ReplicaBook: the replicas it runs, one process per (replica id, generation)
"""

from omnia_infer.inference.agents.host.book import ReplicaBook
from omnia_infer.inference.agents.host.link import CoordinatorLink, LinkDown, LinkRefused
from omnia_infer.inference.agents.host.runtime import AgentRuntime

__all__ = ["AgentRuntime", "CoordinatorLink", "LinkDown", "LinkRefused", "ReplicaBook"]
