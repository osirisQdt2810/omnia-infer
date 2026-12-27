"""An agent process's side of the agent protocol (``omnia-infer agent``): it dials the
coordinator, reports, and carries out its commands on its own ``LocalAgent``; a node agent
(another machine's) also serves its replicas to the gateway through its proxy. Never imports
``coordinator/`` (L14): the two sides meet on the wire.

    runtime.py   AgentRuntime: register, the ordered report stream, the command long-poll
    link.py      CoordinatorLink, LinkDown, LinkRefused: the HTTP calls to the coordinator
    book.py      ReplicaBook: the replicas it runs, one process per (replica id, generation)
    proxy.py     ReplicaProxy: a node agent's data port, its runs' engines behind it
    ledger.py    OrphanLedger: a node agent's engines, written down to end those it left
    holdings.py  Which engines and models are installed on this machine.
"""

from omnia_infer.agent.host.book import ReplicaBook
from omnia_infer.agent.host.link import CoordinatorLink, LinkDown, LinkRefused
from omnia_infer.agent.host.proxy import ReplicaProxy
from omnia_infer.agent.host.runtime import AgentRuntime
from omnia_infer.agent.processes.orphans import OrphanLedger

__all__ = ["AgentRuntime", "CoordinatorLink", "LinkDown", "LinkRefused", "OrphanLedger",
           "ReplicaBook", "ReplicaProxy"]
