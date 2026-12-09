"""``free_slot``: never queue a request behind a full replica while another has a free slot
(waiting for a slot costs a whole reply's time to first token)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from omnia_infer.inference.serving.routing.base import Candidate, Filter, register_filter

if TYPE_CHECKING:
    from omnia_infer.inference.serving.routing.affinity import AffinityMemory
    from omnia_infer.inference.serving.routing.request import RouteRequest


@register_filter("free_slot")
class FreeSlotFilter(Filter):
    """The candidates with room, if any has; else all (the request queues on one of them)."""

    def keep(self, request: "RouteRequest", candidates: Sequence[Candidate],
             memory: "AffinityMemory") -> list[Candidate]:
        return [c for c in candidates if c.has_room] or list(candidates)
