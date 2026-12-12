"""``kv_overlap``: Dynamo's KV-aware cost, ``load + credit · (1 − held / total)``, for a precise
route (D34): a replica's load as the gateway counts it, plus the share of the prompt it would
prefill, weighed by ``[routing] overlap_credit``. Dynamo weighs ``w · prefill blocks + active
blocks``; with requests alike, active blocks are about ``load × total``, and dividing by the
prompt's blocks gives this cost, which reads only the candidates and the index (so its decisions
replay as vectors). At a credit of 1 a full hit is worth exactly one request of load."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from omnia_infer.inference.serving.routing.base import Candidate, Scorer, register_scorer
from omnia_infer.inference.serving.routing.scorers.prefix import PrefixScorer

if TYPE_CHECKING:
    from omnia_infer.core.home.tables import RoutingSettings
    from omnia_infer.inference.serving.routing.affinity import AffinityMemory
    from omnia_infer.inference.serving.routing.request import RouteRequest


@register_scorer("kv_overlap")
class KvOverlapScorer(Scorer):
    """The lowest cost scores 1: ``(max − cost) / (max − min)``, 1.0 for all when the costs are
    equal. It abstains unless the route is precise, so an approximate pool, llama.cpp or a
    desktop decides exactly as without it."""

    def __init__(self, credit: float = 1.0) -> None:
        self.credit = credit

    @classmethod
    def of(cls, settings: "RoutingSettings") -> "KvOverlapScorer":
        return cls(settings.overlap_credit)

    def abstains(self, request: "RouteRequest", candidates: Sequence[Candidate],
                 memory: "AffinityMemory") -> bool:
        return not PrefixScorer.precise(request, candidates, memory)

    def score(self, request: "RouteRequest", candidates: Sequence[Candidate],
              memory: "AffinityMemory") -> list[float]:
        total = request.total_blocks
        costs = [c.load + self.credit * (1.0 - memory.kv.run(c.key, request.blocks)[1] / total)
                 for c in candidates]
        if not costs:
            return []
        most, least = max(costs), min(costs)
        if most == least:
            return [1.0] * len(costs)
        return [(most - cost) / (most - least) for cost in costs]
