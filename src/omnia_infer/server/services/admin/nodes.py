"""``NodeService``: the other machines' agents of a cluster, as ``GET /admin/nodes`` shows them
(admin only, not in the client): each node's state, whether it drains (1.0), epoch, version,
platform and proxy, its devices, its replicas, and what it holds installed. Empty on a server
without ``[nodes]``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from omnia_infer.inference.agents.coordinator import AgentDirectory, AgentSession


class NodeService:
    def __init__(self, directory: Optional["AgentDirectory"]) -> None:
        """``directory``: the coordinator's (None: no nodes)."""
        self._directory = directory

    def nodes(self) -> list[dict]:
        if self._directory is None:
            return []
        rows = {row[0]: row for row in self._directory.node_rows()}
        return [self._node(s, rows[s.node][2]) for s in self._directory.nodes()]

    @staticmethod
    def _node(session: "AgentSession", age: float) -> dict:
        registration = session.registration
        installed = session.installed()
        return {
            "node": session.node, "state": "lost" if session.lost else "live",
            "lost_reason": session.lost_reason or None, "draining": session.draining,
            "epoch": session.epoch,
            "version": registration.agent_version, "platform": registration.platform,
            "data_url": session.data_url, "report_age_seconds": round(age, 1),
            "devices": [{"id": d.device.id, "name": d.device.name,
                         "memory_total_mib": d.device.memory_total_mib,
                         "memory_used_mib": d.device.memory_used_mib,
                         "eligible": d.eligibility.eligible, "why": d.eligibility.reason}
                        for s in session.snapshot.slices for d in s.devices],
            "replicas": [{"id": r.replica_id, "model": r.model, "generation": r.generation,
                          "state": r.state.value} for r in session.snapshot.replicas],
            "engines": {e.engine: list(e.modes) for e in installed.engines},
            "models": list(installed.models),
        }
