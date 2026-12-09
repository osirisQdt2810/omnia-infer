"""``balanced``: keep affinity from piling requests onto one replica. A candidate whose load is
more than a slack above the least loaded one's is dropped: without it, one system prompt shared
by every request (Omnia's own pattern) would send all of them to the replica that saw it
first."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar, Sequence

from omnia_infer.inference.serving.routing.base import Candidate, Filter, register_filter

if TYPE_CHECKING:
    from omnia_infer.inference.serving.routing.affinity import AffinityMemory
    from omnia_infer.inference.serving.routing.request import RouteRequest


@register_filter("balanced")
class BalancedFilter(Filter):
    """Keeps the candidates with ``load <= min + max(ABS_SLACK, ceil(REL_SLACK * min))``."""

    ABS_SLACK: ClassVar[int] = 4
    REL_SLACK: ClassVar[float] = 0.25

    def keep(self, request: "RouteRequest", candidates: Sequence[Candidate],
             memory: "AffinityMemory") -> list[Candidate]:
        if not candidates:
            return []
        least = min(c.load for c in candidates)
        bound = least + max(self.ABS_SLACK, math.ceil(self.REL_SLACK * least))
        return [c for c in candidates if c.load <= bound]
