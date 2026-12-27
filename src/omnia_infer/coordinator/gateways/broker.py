"""``AdmissionBroker``: the supervisor's side of central admission (D29). Gateway worker
processes serve the requests; every request is still admitted here, by the same ``WorkerPool``
code a single process runs: one router, one waiting room per replica, one KV index and one
speculation per pool, so D17, D23 and the saturation verdict hold across every worker exactly as
in one process.

A worker's ``Admit`` spawns a hold: its prompt, when it carries one, is keyed by the pool
(``WorkerPool.keyed``: this process's tokenizer lanes, 0.19, D31); ``ModelManager.admitted`` chooses
the replica and takes a slot; the worker is answered ``Admitted`` (the replica, and a ticket) and
sends the request itself, then releases the ticket with the send's outcome, which settles what the
single process settles after its own send: a stream keeps its slot in a fair room, counts on its
replica until ``StreamEnded``, and the idle clock restarts. A refusal is answered ``Refused``, in
the serving layer's own words, so the worker answers byte for byte what one process would.

With ``resend_unsent`` (agent processes) a replica lost before the request could be sent is
admitted again, until the request's wait is over, exactly as ``WorkerPool.forward`` resends; a
send that never reached the engine is resent by the worker, which asks again.

Holds: ``Ticket`` (one admitted request) and ``AdmissionBroker``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import TYPE_CHECKING, ClassVar, Optional, Union

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.replicas.pool import Unsent
from omnia_infer.core.contracts.admission.refusals import Displaced, LoadTimeout, QueueFull
from omnia_infer.core.contracts.engine.launch import InsufficientMemory
from omnia_infer.core.contracts.gateway.messages import (
    Admit,
    Admitted,
    Outcome,
    RefusalReason,
    Refused,
)
from omnia_infer.core.contracts.routing.source import EnsureRefused
from omnia_infer.core.contracts.wire import UINT32_MAX
from omnia_infer.core.devices import DevicesInUse
from omnia_infer.router.request import RouteRequest
from omnia_infer.router.saturation import Saturated

if TYPE_CHECKING:
    from omnia_infer.coordinator.model_manager import ModelManager
    from omnia_infer.coordinator.replicas.pool import Admission
    from omnia_infer.coordinator.replicas.replica import Worker

_LOG = logging.getLogger(__name__)


@dataclasses.dataclass
class Ticket:
    """One admitted request: its number (the worker releases it by), the worker holding it,
    its replica run, the outcome its release settles, and the hold keeping its slot."""

    number: int
    worker_id: str
    key: str
    release: "asyncio.Future[Outcome]"
    task: "asyncio.Task[None]"
    #: Its stream already ended (or its worker is gone) before its release was settled: a
    #: ``StreamEnded`` read in the same buffer as its ``Release`` arrives before the hold
    #: resumes. Settled as a reply, never as a stream left holding its slot.
    ended: bool = False


class AdmissionBroker:
    """Admits gateway workers' requests through the coordinator's pools."""

    #: The pause before a request whose replica was lost is admitted again.
    resend_pause_seconds: ClassVar[float] = 0.1

    def __init__(self, manager: "ModelManager") -> None:
        self._manager = manager
        self._number = 0
        #: Ticket numbers held now (a ticket's, or its stream's).
        self._numbers: set[int] = set()
        #: Admits not answered yet: (worker, call) -> their hold.
        self._calls: dict[tuple[str, int], asyncio.Task] = {}
        #: Tickets admitted, not yet released: (worker, number) -> ticket.
        self._tickets: dict[tuple[str, int], Ticket] = {}
        #: Streams released as streaming, not yet ended: (worker, number) -> their replica.
        self._streams: dict[tuple[str, int], "Worker"] = {}

    def held(self) -> int:
        """Tickets held and streams relayed, over every worker."""
        return len(self._tickets) + len(self._streams)

    # --- admitting -----------------------------------------------------------------------------
    async def admit(self, worker_id: str, admit: Admit) -> Union[Admitted, Refused]:
        """``admit`` answered: once its replica and slot are held, or with why not. Cancelled
        (the worker's connection is gone), it withdraws from its room."""
        loop = asyncio.get_running_loop()
        granted: asyncio.Future = loop.create_future()
        key = (worker_id, admit.call)
        hold = asyncio.ensure_future(self._hold(worker_id, admit, granted))
        hold.add_done_callback(lambda done: self._ended(admit, done, granted))
        self._calls[key] = hold
        try:
            return await granted
        except asyncio.CancelledError:
            hold.cancel()
            raise
        finally:
            if self._calls.get(key) is hold:
                del self._calls[key]

    async def _hold(self, worker_id: str, admit: Admit, granted: asyncio.Future) -> None:
        """Admit, answer, then hold the slot until the ticket is released (or the worker is
        forgotten); a replica lost before the send is admitted again, within the wait."""
        ref = ModelRef(admit.model, Mode(admit.mode))
        request = RouteRequest.of_digest(admit.digest) if admit.digest is not None else None
        flow = admit.flow.flow() if admit.flow is not None else None
        loop = asyncio.get_running_loop()
        began = loop.time()
        pool = self._manager.pool(ref)
        if admit.prompt is not None and request is not None and not request.blocks:
            # Keyed here, as one process keys it (D31): a worker sends its prompt, never keys.
            request = await pool.keyed(request, admit.prompt.path,
                                       admit.prompt.body.encode("utf-8", "surrogatepass"))
        deadline = began + (admit.wait_seconds or pool.load_wait_seconds)
        while True:
            try:
                async with self._manager.admitted(ref, request, flow) as admission:
                    number, outcome = await self._granted(worker_id, admit, admission,
                                                          granted, loop.time() - began)
                    self._settle(worker_id, number, admission, outcome)
                return
            except Unsent as exc:
                if granted.done():
                    raise
                if loop.time() + self.resend_pause_seconds >= deadline:
                    raise LoadTimeout(f"{pool.model_id!r} could not take the request within "
                                      f"{pool.load_wait_seconds:.0f}s: {exc}") from exc
                _LOG.info("[%s] a request that was not sent is sent again: %s", pool.model_id,
                          exc)
                await asyncio.sleep(self.resend_pause_seconds)

    async def _granted(self, worker_id: str, admit: Admit, admission: "Admission",
                       granted: asyncio.Future, waited: float) -> tuple[int, Outcome]:
        """Answer ``Admitted`` and wait for the ticket's release; the ticket, and its outcome.

        Raises:
            CancelledError: the call was withdrawn (cancelled, or its worker forgotten) while
                its slot was handed to it: a cancel Python 3.10's ``wait_for`` may swallow.
        """
        if self._calls.get((worker_id, admit.call)) is not asyncio.current_task():
            raise asyncio.CancelledError
        number = self._next_number()
        release: asyncio.Future = asyncio.get_running_loop().create_future()
        task = asyncio.current_task()
        assert task is not None
        ticket = Ticket(number, worker_id, admission.key, release, task)
        self._tickets[(worker_id, number)] = ticket
        self._calls.pop((worker_id, admit.call), None)
        worker = admission.worker
        worker.touch()
        base_url, proxied = worker.address()
        granted.set_result(Admitted(
            admit.call, number, admission.key, base_url, proxied,
            worker.route_headers() if proxied else {}, admission.predicted,
            admission.resend_unsent, waited))
        try:
            outcome = await release
            if outcome is Outcome.STREAMING and ticket.ended:
                outcome = Outcome.DONE  # its stream ended before this settled: no stream to keep
            return number, outcome
        finally:
            self._tickets.pop((worker_id, number), None)
            self._numbers.discard(number)

    def _settle(self, worker_id: str, number: int, admission: "Admission",
                outcome: Outcome) -> None:
        """What one process does once its send is over: a stream keeps its slot (a fair room)
        and counts on its replica; a reply restarts the idle clock; a node's proxy is counted
        reached, or not."""
        worker = admission.worker
        if outcome is Outcome.STREAMING:
            if admission.slot is not None:
                admission.slot.keep()
            worker.streams += 1
            self._streams[(worker_id, number)] = worker
            self._numbers.add(number)
        if outcome in (Outcome.DONE, Outcome.STREAMING):
            worker.touch()
        if worker.address()[1] and outcome is not Outcome.FAILED:
            worker.answered(reached=outcome is not Outcome.UNREACHABLE)

    # --- the worker's one-way messages ---------------------------------------------------------
    def release(self, worker_id: str, ticket: int, outcome: Outcome) -> None:
        """``ticket``'s send is over; an unknown or settled ticket is ignored."""
        held = self._tickets.get((worker_id, ticket))
        if held is not None and not held.release.done():
            held.release.set_result(outcome)

    def stream_ended(self, worker_id: str, ticket: int) -> None:
        """``ticket``'s streamed reply has ended: its replica is told (a fair room hands its slot
        on). Once; an unknown ticket is ignored."""
        worker = self._streams.pop((worker_id, ticket), None)
        if worker is not None:
            self._numbers.discard(ticket)
            worker.finish_stream()
            return
        held = self._tickets.get((worker_id, ticket))
        if held is not None:  # released, not yet settled: settled as ended
            held.ended = True

    def cancel(self, worker_id: str, call: int) -> None:
        """``call``'s client is gone before it was admitted: it leaves its room. A call already
        admitted is released by the worker instead."""
        hold = self._calls.pop((worker_id, call), None)
        if hold is not None:
            hold.cancel()

    def forget(self, worker_id: str) -> int:
        """``worker_id`` is gone: every admit it waits for is withdrawn, every ticket it holds
        released (``FAILED``), every stream it relayed ended. How many tickets and streams it
        held."""
        for key in [k for k in self._calls if k[0] == worker_id]:
            self._calls.pop(key).cancel()
        released = 0
        for held in [t for k, t in self._tickets.items() if k[0] == worker_id]:
            held.ended = True  # a stream it released but not yet settled is never kept
            if not held.release.done():
                held.release.set_result(Outcome.FAILED)
            released += 1
        for key in [k for k in self._streams if k[0] == worker_id]:
            self._numbers.discard(key[1])
            self._streams.pop(key).finish_stream()
            released += 1
        return released

    # --- helpers -------------------------------------------------------------------------------
    def _next_number(self) -> int:
        """The next ticket number: a uint32, never 0, never one still held."""
        while True:
            self._number = self._number % UINT32_MAX + 1
            if self._number not in self._numbers:
                self._numbers.add(self._number)
                return self._number

    def _ended(self, admit: Admit, hold: asyncio.Task, granted: asyncio.Future) -> None:
        """A hold that ended before its grant answers why (a refusal); one that ended after it
        with an error is logged (never left unread)."""
        if not granted.done():
            granted.set_result(self._refused(admit, hold))
            return
        if hold.cancelled():
            return
        exc = hold.exception()
        if exc is not None:
            _LOG.error("settling request %s for %s failed", admit.request_id or "?",
                       admit.model, exc_info=exc)

    @staticmethod
    def _refused(admit: Admit, hold: asyncio.Task) -> Refused:
        """The serving layer's "not now" that ended ``hold``, as the worker is told it."""
        if hold.cancelled():
            return Refused(admit.call, RefusalReason.UNAVAILABLE, "the request was withdrawn")
        exc: Optional[BaseException] = hold.exception()
        reason, retry_after, reason_code = AdmissionBroker._reason(exc)
        if reason is RefusalReason.UNAVAILABLE:
            _LOG.error("admitting request %s for %s failed", admit.request_id or "?",
                       admit.model, exc_info=exc)
        message = (str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc))
        return Refused(admit.call, reason, message, retry_after, reason_code)

    @staticmethod
    def _reason(exc: Optional[BaseException]) -> tuple[RefusalReason, int, str]:
        if isinstance(exc, Displaced):
            return RefusalReason.DISPLACED, 0, ""
        if isinstance(exc, QueueFull):
            return RefusalReason.QUEUE_FULL, 0, ""
        if isinstance(exc, LoadTimeout):
            return RefusalReason.LOAD_TIMEOUT, 0, ""
        if isinstance(exc, Saturated):
            return RefusalReason.SATURATED, exc.retry_after, ""
        if isinstance(exc, InsufficientMemory):
            return RefusalReason.INSUFFICIENT_MEMORY, 0, exc.reason_code
        if isinstance(exc, DevicesInUse):
            return RefusalReason.IN_USE_BY_ANOTHER_USER, 0, exc.reason_code
        if isinstance(exc, EnsureRefused):
            return RefusalReason.ENGINE_BUSY, 0, ""
        if isinstance(exc, KeyError):
            return RefusalReason.NOT_REGISTERED, 0, ""
        return RefusalReason.UNAVAILABLE, 0, ""
