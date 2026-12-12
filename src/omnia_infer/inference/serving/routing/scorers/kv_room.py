"""``kv_room``: the more of its KV cache a replica's engine has free, the higher it scores (§6.2's
KV utilisation, D11's second signal: it lags behind a burst, so it weighs less than the
gateway's own count)."""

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


@register_scorer("kv_room")
class KvRoomScorer(Scorer):
    """``1 - kv_usage``, clamped to 0..1; :data:`NEUTRAL` for a candidate whose engine has not
    said (a replica just started). When none has said (llama.cpp, MLX, a fake engine) it
    abstains: the choice is exactly the one made without it."""

    def abstains(self, request: "RouteRequest", candidates: Sequence[Candidate],
                 memory: "AffinityMemory") -> bool:
        return all(c.kv_usage is None for c in candidates)

    def score(self, request: "RouteRequest", candidates: Sequence[Candidate],
              memory: "AffinityMemory") -> list[float]:
        return [NEUTRAL if c.kv_usage is None else min(1.0, max(0.0, 1.0 - c.kv_usage))
                for c in candidates]
