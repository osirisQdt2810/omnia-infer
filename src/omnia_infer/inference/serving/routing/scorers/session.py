"""``session``: a conversation goes back to the replica that served its last turn, which holds
its earlier turns in its cache (§6.2's session affinity)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from omnia_infer.inference.serving.routing.base import (
    NEUTRAL,
    Candidate,
    Scorer,
    register_scorer,
)

if TYPE_CHECKING:
    from omnia_infer.inference.serving.routing.affinity import AffinityMemory
    from omnia_infer.inference.serving.routing.request import RouteRequest


@register_scorer("session")
class SessionScorer(Scorer):
    """1.0 for the session's replica, 0.0 for the others; :data:`NEUTRAL` for all with no
    session, none remembered, or its replica not among the candidates."""

    def score(self, request: "RouteRequest", candidates: Sequence[Candidate],
              memory: "AffinityMemory") -> list[float]:
        owner = memory.sessions.owner(request.session) if request.session else None
        if owner is None or all(c.key != owner for c in candidates):
            return [NEUTRAL] * len(candidates)
        return [1.0 if c.key == owner else 0.0 for c in candidates]
