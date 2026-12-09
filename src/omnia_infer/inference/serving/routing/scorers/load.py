"""``load``: the fewer requests a replica has under way, as the gateway counts them (D11), the
higher it scores."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from omnia_infer.inference.serving.routing.base import Candidate, Scorer, register_scorer

if TYPE_CHECKING:
    from omnia_infer.inference.serving.routing.affinity import AffinityMemory
    from omnia_infer.inference.serving.routing.request import RouteRequest


@register_scorer("load")
class LoadScorer(Scorer):
    """Min-max: ``(max - load) / (max - min)``; 1.0 for all when their loads are equal."""

    def score(self, request: "RouteRequest", candidates: Sequence[Candidate],
              memory: "AffinityMemory") -> list[float]:
        loads = [c.load for c in candidates]
        if not loads:
            return []
        most, least = max(loads), min(loads)
        if most == least:
            return [1.0] * len(loads)
        return [(most - load) / (most - least) for load in loads]
