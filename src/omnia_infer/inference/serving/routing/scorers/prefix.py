"""``prefix``: a replica the router already sent this prompt's start to likely holds it in its
cache (approximate prefix affinity, §6.6)."""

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


@register_scorer("prefix")
class PrefixScorer(Scorer):
    """The share of the prompt's chunks each candidate holds as a leading run;
    :data:`NEUTRAL` for a prompt with no full chunk."""

    def score(self, request: "RouteRequest", candidates: Sequence[Candidate],
              memory: "AffinityMemory") -> list[float]:
        if not request.chunks:
            return [NEUTRAL] * len(candidates)
        return [memory.prefixes.run(c.key, request.chunks) / len(request.chunks)
                for c in candidates]
