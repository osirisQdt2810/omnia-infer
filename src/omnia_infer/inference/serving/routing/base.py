"""What the router is built of (§6.2, D6): the candidate a plugin reads, the three plugin kinds
(filters, scorers, a picker), their registries, and the meter a route records into.

Holds: ``Candidate`` (one running replica, as the gateway counts it), ``RouteMeter`` (what a
route records; ``RefMeter`` satisfies it), and the ABCs ``Filter``, ``Scorer`` and ``Picker``,
each registered by name (``@register_filter``, ``@register_scorer``, ``@register_picker``) and
named in ``[routing]``.
"""

from __future__ import annotations

import abc
import dataclasses
from typing import TYPE_CHECKING, ClassVar, Optional, Protocol, Sequence

from omnia_infer.core.registry import Registry

if TYPE_CHECKING:
    from omnia_infer.core.home.tables import RoutingSettings
    from omnia_infer.inference.serving.routing.affinity import AffinityMemory
    from omnia_infer.inference.serving.routing.request import RouteRequest

#: A scorer's answer with no evidence: neither attracts nor repels.
NEUTRAL: float = 0.5


@dataclasses.dataclass(frozen=True)
class Candidate:
    """One running replica a request may go to, read from the gateway's own counts (D11)."""

    #: ``<replica id>/<generation>``: one run of one replica.
    key: str
    #: Requests in flight, waiting for a slot, and streams still relayed.
    load: int
    #: Requests waiting for a slot.
    waiting: int
    #: The engine's sequence limit: requests it serves at once.
    limit: int
    #: Its waiting room is full: a request sent there is refused (``queue_full``). The router
    #: never chooses it while another candidate has room.
    queue_full: bool = False
    #: The share of its KV cache in use, as its engine last reported it (D11's second,
    #: lagging signal); None when unknown.
    kv_usage: Optional[float] = None

    @property
    def has_room(self) -> bool:
        """Whether a request sent now starts at once, without waiting for a slot."""
        return self.load < self.limit


class RouteMeter(Protocol):
    """What a route records; routing never imports the serving metrics themselves."""

    def routed(self, reason: str) -> None: ...

    def prefix_chunks(self, matched: int, missed: int) -> None: ...

    def prefix_blocks(self, matched: int, missed: int) -> None: ...

    def saturated(self, action: str) -> None: ...


class Filter(abc.ABC):
    """Drops the candidates a request should not go to. Stateless."""

    registry_name: ClassVar[str]

    @abc.abstractmethod
    def keep(self, request: "RouteRequest", candidates: Sequence[Candidate],
             memory: "AffinityMemory") -> list[Candidate]:
        """The candidates to keep, in their order (an empty answer is ignored)."""


class Scorer(abc.ABC):
    """Rates each candidate for a request. Stateless: it reads the memory, never writes it."""

    registry_name: ClassVar[str]

    @classmethod
    def of(cls, settings: "RoutingSettings") -> "Scorer":
        """One built for a profile's ``settings`` (most scorers take none of them)."""
        return cls()

    @abc.abstractmethod
    def score(self, request: "RouteRequest", candidates: Sequence[Candidate],
              memory: "AffinityMemory") -> list[float]:
        """One value in 0..1 per candidate, in order; :data:`NEUTRAL` for all with no
        evidence."""

    def abstains(self, request: "RouteRequest", candidates: Sequence[Candidate],
                 memory: "AffinityMemory") -> bool:
        """Whether it is left out of this choice altogether, its weight too: a signal no
        candidate has (so a pool whose engines report no gauges, or a route that is not
        precise, totals exactly as before the scorer existed, to the last bit). False: it
        answers :data:`NEUTRAL` instead."""
        return False


class Picker(abc.ABC):
    """Chooses one candidate from the weighted totals of the scorers."""

    registry_name: ClassVar[str]
    #: False: it chooses without the scores, and no scorer runs.
    uses_scores: ClassVar[bool] = True

    @abc.abstractmethod
    def pick(self, totals: Sequence[float]) -> int:
        """An index into the candidates ``totals`` rates, in order."""


FILTERS: Registry[Filter] = Registry("router filter")
register_filter = FILTERS.register
SCORERS: Registry[Scorer] = Registry("router scorer")
register_scorer = SCORERS.register
PICKERS: Registry[Picker] = Registry("router picker")
register_picker = PICKERS.register
