"""Fair admission within one replica's waiting room (D23): stdlib only.

Slots go out by start-time fair queuing (SFQ) over tenants, one unit of cost per request:
a request's start tag is ``max(V, its tenant's last finish tag)``, its finish tag
``start + 1 / weight``, and the next slot goes to the lowest ``(rank, start, seq)``, where
``rank`` is its tenant's priority class (strict priority: a class is served only while no
higher one waits) and ``V`` the start tag last served. A tenant's backlog therefore takes slots
in proportion to its weight, whatever the others send, and a single tenant is served first in,
first out.

When the room is full, a newcomer may still enter by displacing one place (:class:`FairShare`):
of a lower class first; else, within its class, when it holds less than its weighted share of
the room and another tenant holds more than its own.

Holds: ``Flow``, ``Ticket``, ``FairOrder``, ``Place``, ``FairShare``.
"""

from __future__ import annotations

import dataclasses
import heapq
from typing import Optional, Sequence


@dataclasses.dataclass(frozen=True)
class Flow:
    """Who a request is for: its tenant, its weight and its priority class (0 first)."""

    tenant: str
    weight: float = 1.0
    rank: int = 1


@dataclasses.dataclass(eq=False)
class Ticket:
    """One request waiting for a slot, with its tags."""

    flow: Flow
    seq: int
    start: float
    finish: float


class FairOrder:
    """The order slots go out in: SFQ within a class, strict priority across classes."""

    def __init__(self) -> None:
        self._virtual = 0.0
        self._seq = 0
        self._heap: list[tuple[int, float, int, Ticket]] = []
        self._live: set[Ticket] = set()
        self._last_finish: dict[str, float] = {}
        self._waiting: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._live)

    def arrive(self, flow: Flow) -> Ticket:
        """A request of ``flow`` asks for a slot: its tagged ticket."""
        start = max(self._virtual, self._last_finish.get(flow.tenant, 0.0))
        ticket = Ticket(flow, self._seq, start, start + 1.0 / flow.weight)
        self._seq += 1
        self._last_finish[flow.tenant] = ticket.finish
        self._waiting[flow.tenant] = self._waiting.get(flow.tenant, 0) + 1
        self._live.add(ticket)
        heapq.heappush(self._heap, (flow.rank, start, ticket.seq, ticket))
        return ticket

    def next(self) -> Optional[Ticket]:
        """The ticket the next free slot goes to (out of the order now); None when none
        waits."""
        while self._heap:
            _rank, start, _seq, ticket = heapq.heappop(self._heap)
            if ticket not in self._live:
                continue  # withdrawn
            self._live.discard(ticket)
            self._virtual = max(self._virtual, start)
            self._left(ticket.flow.tenant)
            self._forget_idle()
            return ticket
        return None

    def withdraw(self, ticket: Ticket) -> None:
        """``ticket`` leaves before its slot (its request gave up or was displaced); its
        tenant's last tag is rolled back when it was the last one. Nothing for a ticket no
        longer waiting."""
        if ticket not in self._live:
            return
        self._live.discard(ticket)
        tenant = ticket.flow.tenant
        if self._last_finish.get(tenant) == ticket.finish:
            self._last_finish[tenant] = ticket.start
        self._left(tenant)
        self._forget_idle()

    def _left(self, tenant: str) -> None:
        self._waiting[tenant] -= 1
        if not self._waiting[tenant]:
            del self._waiting[tenant]

    def _forget_idle(self) -> None:
        """A tenant with nothing waiting and no tag ahead of ``V`` is forgotten."""
        for tenant in [t for t, finish in self._last_finish.items()
                       if t not in self._waiting and finish <= self._virtual]:
            del self._last_finish[tenant]


@dataclasses.dataclass(eq=False)
class Place:
    """One request holding a place in a waiting room; ``seq`` orders them by age."""

    flow: Flow
    seq: int


class FairShare:
    """Whose place a newcomer takes when the room is full."""

    @staticmethod
    def victim(arriving: Flow, places: Sequence[Place], depth: int) -> Optional[Place]:
        """The place ``arriving`` displaces from a full room of ``depth`` holding ``places``;
        None when it may displace none (it is refused, as before).

        First a place of a lower class than the newcomer's: of the lowest class, of the tenant
        holding the most places there, the youngest. Else, within its class, only when the
        newcomer would still hold no more than its share (``depth * weight / total weight`` of
        the tenants there and itself) and another tenant holds more than its own: the youngest
        place of the tenant most over its share. Never a place of its own tenant, never one of
        a higher class.
        """
        lower = [p for p in places
                 if p.flow.rank > arriving.rank and p.flow.tenant != arriving.tenant]
        if lower:
            worst = max(p.flow.rank for p in lower)
            lower = [p for p in lower if p.flow.rank == worst]
            counts = FairShare._counts(lower)
            most = max(counts.values())
            return max((p for p in lower if counts[p.flow.tenant] == most),
                       key=lambda p: p.seq)
        same = [p for p in places if p.flow.rank == arriving.rank]
        counts = FairShare._counts(same)
        weights = {p.flow.tenant: p.flow.weight for p in same}
        weights[arriving.tenant] = arriving.weight
        total = sum(weights.values())

        def share(tenant: str) -> float:
            return depth * weights[tenant] / total

        if counts.get(arriving.tenant, 0) + 1 > share(arriving.tenant):
            return None
        over = {t: n - share(t) for t, n in counts.items()
                if t != arriving.tenant and n > share(t)}
        if not over:
            return None
        tenant = max(over, key=lambda t: (over[t], counts[t]))
        return max((p for p in same if p.flow.tenant == tenant), key=lambda p: p.seq)

    @staticmethod
    def _counts(places: Sequence[Place]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for place in places:
            counts[place.flow.tenant] = counts.get(place.flow.tenant, 0) + 1
        return counts
