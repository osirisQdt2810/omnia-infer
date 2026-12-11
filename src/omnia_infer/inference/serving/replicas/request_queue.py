"""``RequestQueue``: per worker, concurrency slots plus a bounded waiting room.

``[queue] depth = 16, timeout_seconds = 120``: a request past the slots waits in a FIFO room no
deeper than ``depth``; past that, or past ``timeout_seconds`` in it, the answer is
``503 queue_full`` with ``Retry-After`` — never an unbounded wait. A request waiting for its
replica to load (:meth:`RequestQueue.wait_for_start`) takes a place in the same room, for at most
``[queue] load_wait_seconds``; past that it is ``503 model_not_ready`` (:class:`LoadTimeout`),
while the load itself goes on.

With ``fair`` (tenancy, ``[tenants]``: D23) the same room orders its requests across tenants:
slots go out by :class:`~omnia_infer.inference.serving.replicas.fairness.FairOrder` rather than
first come, and a request arriving at a full room may take the place of one a
:class:`~omnia_infer.inference.serving.replicas.fairness.FairShare` names (that one is answered
:class:`Displaced`). A streamed reply keeps its slot until the stream ends
(:meth:`RequestQueue.end_stream`), not only until its headers: the room's order then governs
when a stream may start on the engine. Without ``fair`` the room is exactly the FIFO it always
was.

Holds: ``QueueFull``, ``Displaced``, ``LoadTimeout``, ``Slot``, ``RequestQueue``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from typing import AsyncIterator, Awaitable, Optional

from omnia_infer.inference.serving.replicas.fairness import (
    FairOrder,
    FairShare,
    Flow,
    Place,
    Ticket,
)

#: A request that names no tenant in a fair room.
_ANONYMOUS = Flow("")


class QueueFull(RuntimeError):
    """The waiting room is full, or the wait timed out. Try again shortly."""


class Displaced(QueueFull):
    """Its place went to a tenant under its fair share, or of a higher priority."""


class LoadTimeout(RuntimeError):
    """The model did not finish loading (or find room to load) within the wait allowed; it may
    still be loading. Try again shortly."""


class Slot:
    """A fair room's slot, held by one admitted request: :meth:`keep` passes it to the
    request's stream, which frees it when it ends (``RequestQueue.end_stream``)."""

    def __init__(self) -> None:
        self.kept = False

    def keep(self) -> None:
        self.kept = True


@dataclasses.dataclass(eq=False)
class _Waiter:
    """One place in a fair room: what it waits as, and the future that ends its wait."""

    place: Place
    kind: str
    future: "asyncio.Future[None]"
    ticket: Optional[Ticket] = None
    gone: bool = False


class RequestQueue:
    def __init__(self, max_concurrency: int = 1, depth: int = 16,
                timeout_seconds: float = 120.0, *, fair: bool = False) -> None:
        self.max_concurrency = max_concurrency
        self.depth = depth
        self.timeout_seconds = timeout_seconds
        self.fair = fair
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._waiting = 0
        self._awaiting_start = 0
        self._held = 0
        self._in_flight = 0
        self._count_lock = asyncio.Lock()
        #: A fair room's own state: free slots, the order they go out in, every place.
        self._free = max_concurrency
        self._order = FairOrder()
        self._places: dict[Place, _Waiter] = {}
        self._slot_waiters: dict[Ticket, _Waiter] = {}
        self._seq = 0
        #: Slots held by streams still being relayed (a fair room's).
        self._streams = 0

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def waiting(self) -> int:
        """Requests waiting for a slot on a running replica (not those waiting for it to
        load): they will run on it, so a replica with any is not idle."""
        return self._waiting

    @property
    def awaiting_start(self) -> int:
        """Requests waiting for this replica's start, to run on it the moment it is up."""
        return self._awaiting_start

    @property
    def held(self) -> int:
        """Requests held at its pool's door while the pool drains."""
        return self._held

    @property
    def full(self) -> bool:
        """Whether its waiting room is full: a request that must wait here now is refused
        (``QueueFull``)."""
        return self._waiting + self._awaiting_start + self._held >= self.depth

    def full_for(self, flow: Optional[Flow]) -> bool:
        """Whether a request of ``flow`` must be refused here (D17): the room is full and, in a
        fair room, it may take no one's place. Not fair, or no flow: :attr:`full`."""
        if not self.fair or flow is None or not self.full:
            return self.full
        return FairShare.victim(flow, list(self._places), self.depth) is None

    async def _enter(self) -> None:
        async with self._count_lock:
            if self.full:
                raise QueueFull("the queue is full; try again shortly")

    @contextlib.asynccontextmanager
    async def admit(self, flow: Optional[Flow] = None) -> AsyncIterator[Optional[Slot]]:
        """One request's slot: counted in flight for its life. FIFO over the semaphore (asyncio's
        own ``Semaphore`` already wakes waiters in the order they asked); in a fair room, in
        ``flow``'s fair turn, yielding its :class:`Slot` (None in a FIFO room).

        Raises:
            QueueFull: the waiting room is full, or the wait timed out.
            Displaced: (fair) its place went to another tenant's request.
        """
        if self.fair:
            async with self._fair_admit(flow or _ANONYMOUS) as slot:
                yield slot
            return
        await self._enter()
        if not self._semaphore.locked():
            # A free slot is taken at once, never counted as waiting: before 3.12 ``wait_for``
            # runs the acquire as a task of its own, so a burst counted as waiting meanwhile
            # filled the room and was refused with every slot free.
            await self._semaphore.acquire()
        else:
            self._waiting += 1
            try:
                try:
                    await asyncio.wait_for(self._semaphore.acquire(),
                                           timeout=self.timeout_seconds)
                except asyncio.TimeoutError:
                    raise QueueFull("timed out waiting for a free slot") from None
            finally:
                self._waiting -= 1
        self._in_flight += 1
        try:
            yield
        finally:
            self._in_flight -= 1
            self._semaphore.release()

    async def wait_for_start(self, started: Awaitable[object], timeout: float, *,
                             held: bool = False, flow: Optional[Flow] = None) -> None:
        """Wait for ``started`` within ``timeout`` seconds, holding a place in the waiting room
        meanwhile: the replica's own start (counted in :attr:`awaiting_start`: the request is
        to run on it), or with ``held`` its pool's door reopening (counted for the depth only:
        it waits for the replica to go, not to stay).

        Raises:
            QueueFull: the waiting room is already full.
            Displaced: (fair) its place went to another tenant's request; the start goes on.
            LoadTimeout: ``started`` did not finish within ``timeout``.
        """
        if self.fair:
            await self._fair_wait_for_start(started, timeout, held, flow or _ANONYMOUS)
            return
        await self._enter()
        step = (0, 1) if held else (1, 0)
        self._awaiting_start, self._held = self._awaiting_start + step[0], self._held + step[1]
        try:
            await asyncio.wait_for(started, timeout=max(timeout, 0.0))
        except asyncio.TimeoutError:
            raise LoadTimeout(f"not loaded within {timeout:.0f}s; it may still be loading, "
                              "try again shortly") from None
        finally:
            self._awaiting_start, self._held = (self._awaiting_start - step[0],
                                                self._held - step[1])

    # --- a fair room (D23) ---------------------------------------------------------------------
    def _fair_enter(self, flow: Flow, kind: str) -> _Waiter:
        """A place for ``flow``, displacing another when the room is full.

        Raises:
            QueueFull: the room is full and it may take no one's place.
        """
        if self.full:
            victim = FairShare.victim(flow, list(self._places), self.depth)
            if victim is None:
                raise QueueFull("the queue is full; try again shortly")
            waiter = self._places[victim]
            self._leave(waiter)
            if not waiter.future.done():
                waiter.future.set_exception(Displaced(
                    "its place in the queue went to another tenant's request; try again "
                    "shortly"))
        place = Place(flow, self._seq)
        self._seq += 1
        waiter = _Waiter(place, kind, asyncio.get_running_loop().create_future())
        self._places[place] = waiter
        self._count(kind, 1)
        return waiter

    def _leave(self, waiter: _Waiter) -> None:
        """``waiter`` no longer holds a place (granted, displaced or gone). Once only."""
        if waiter.gone:
            return
        waiter.gone = True
        del self._places[waiter.place]
        self._count(waiter.kind, -1)

    def _count(self, kind: str, step: int) -> None:
        if kind == "slot":
            self._waiting += step
        elif kind == "start":
            self._awaiting_start += step
        else:
            self._held += step

    @contextlib.asynccontextmanager
    async def _fair_admit(self, flow: Flow) -> AsyncIterator[Slot]:
        if self._free > 0 and not self._order:
            # A free slot and nobody waiting: taken at once, its tag still charged.
            self._order.arrive(flow)
            self._order.next()
            self._free -= 1
            self._in_flight += 1
        else:
            await self._wait_for_slot(flow)
        slot = Slot()
        try:
            yield slot
        finally:
            if slot.kept:
                self._in_flight -= 1
                self._streams += 1
            else:
                self._release()

    def end_stream(self) -> None:
        """A stream that kept its slot has ended: the slot goes to the next request in fair
        order. Nothing in a FIFO room (a stream never kept a slot there)."""
        if self._streams:
            self._streams -= 1
            self._hand_over()

    async def _wait_for_slot(self, flow: Flow) -> None:
        """Wait for :meth:`_release` to hand this request a slot (counted in flight from then).

        Raises:
            QueueFull: the room is full, or the wait timed out.
            Displaced: its place went to another tenant's request.
        """
        waiter = self._fair_enter(flow, "slot")
        ticket = waiter.ticket = self._order.arrive(flow)
        self._slot_waiters[ticket] = waiter
        try:
            await asyncio.wait_for(waiter.future, timeout=self.timeout_seconds)
        except BaseException as exc:
            future = waiter.future
            if future.done() and not future.cancelled() and future.exception() is None:
                self._release()  # handed a slot just as it gave up: pass it on
            else:
                self._order.withdraw(ticket)
                self._slot_waiters.pop(ticket, None)
            if isinstance(exc, asyncio.TimeoutError):
                raise QueueFull("timed out waiting for a free slot") from None
            raise
        finally:
            self._leave(waiter)

    def _release(self) -> None:
        """A request's slot is free: straight to the next ticket in fair order, else back to
        the room."""
        self._in_flight -= 1
        self._hand_over()

    def _hand_over(self) -> None:
        while True:
            ticket = self._order.next()
            if ticket is None:
                self._free += 1
                return
            waiter = self._slot_waiters.pop(ticket)
            if waiter.future.done():
                continue
            self._leave(waiter)
            self._in_flight += 1
            waiter.future.set_result(None)
            return

    async def _fair_wait_for_start(self, started: Awaitable[object], timeout: float,
                                   held: bool, flow: Flow) -> None:
        waiter = self._fair_enter(flow, "held" if held else "start")
        start = asyncio.ensure_future(started)
        try:
            done, _pending = await asyncio.wait({start, waiter.future},
                                                timeout=max(timeout, 0.0),
                                                return_when=asyncio.FIRST_COMPLETED)
            if start in done:
                start.result()
                return
            if waiter.future in done:
                waiter.future.result()
            raise LoadTimeout(f"not loaded within {timeout:.0f}s; it may still be loading, "
                              "try again shortly")
        finally:
            if not start.done():
                start.cancel()  # the start itself is shielded (Worker.started): it goes on
            if waiter.future.done() and not waiter.future.cancelled():
                waiter.future.exception()  # read, so a displacement is never left unretrieved
            self._leave(waiter)
