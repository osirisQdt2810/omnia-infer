"""``prefix``: a replica that holds this prompt's start in its cache saves its prefill: read from
its engine's KV events where every candidate streams them (precise, D25), else guessed from
where the router sent the prompt's start before (approximate, §6.6, D7)."""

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
    """Precise (D25) when the request has block keys and every candidate's engine streams its
    KV events, at that block size: the tier-weighted share of the prompt's blocks each one
    holds as a leading run (of :attr:`RouteRequest.total_blocks`: a partial keying's known
    blocks over its estimated whole). Else approximate: the share of its chunks each was sent
    before as a leading run. :data:`NEUTRAL` for a prompt with neither."""

    def score(self, request: "RouteRequest", candidates: Sequence[Candidate],
              memory: "AffinityMemory") -> list[float]:
        if self.precise(request, candidates, memory):
            blocks, total = request.blocks, request.total_blocks
            return [memory.kv.run(c.key, blocks)[1] / total for c in candidates]
        if not request.chunks:
            return [NEUTRAL] * len(candidates)
        return [memory.prefixes.run(c.key, request.chunks) / len(request.chunks)
                for c in candidates]

    @staticmethod
    def precise(request: "RouteRequest", candidates: Sequence[Candidate],
                memory: "AffinityMemory") -> bool:
        """Whether the engines' own index decides: block keys, and every candidate live at
        the request's block size."""
        if not request.blocks:
            return False
        keys = [c.key for c in candidates]
        return memory.kv.live(keys) and memory.kv.block_tokens(keys) == request.block_tokens
