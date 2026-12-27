"""``AdmissionBroker``: the supervisor's side of central admission (D29). Gateway worker
processes serve the requests; every request is still admitted here, by the same ``PoolAdmission``
a single process asks: one router, one waiting room per replica, one KV index and one speculation
per pool, so D17, D23 and the saturation verdict hold across every worker exactly as in one
process.

A worker's ``Admit`` is answered ``Admitted`` (the replica, and a ticket) once its slot is held, or
``Refused``, in the coordinator's own words, so the worker answers byte for byte what one process
would. The worker sends the request itself, then releases the ticket with the send's outcome,
which settles the grant as one process settles its own: a stream counts on its replica until
``StreamEnded``.

A send that never reached the engine is sent again by the worker, which asks for a new place.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Callable, Union

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.contracts.admission.grant import Outcome
from omnia_infer.core.contracts.admission.refusals import NotNow, RefusalReason
from omnia_infer.core.contracts.gateway.messages import Admit, Admitted, Refused
from omnia_infer.core.contracts.wire import UINT32_MAX

if TYPE_CHECKING:
    from omnia_infer.coordinator.admission import PoolAdmission
    from omnia_infer.coordinator.replicas.grant import PoolGrant

_LOG = logging.getLogger(__name__)
#: One worker's call, or its ticket: ``(worker id, number)``.
_Held = tuple[str, int]


class AdmissionBroker:
    """Admits gateway workers' requests through the coordinator's pools."""

    def __init__(self, admission: "PoolAdmission") -> None:
        self._admission = admission
        self._number = 0
        #: Ticket numbers held now (a ticket's, or its stream's).
        self._numbers: set[int] = set()
        #: Admits not answered yet.
        self._calls: dict[_Held, asyncio.Task] = {}
        #: Tickets admitted, not yet released, and streams released as such, not yet ended.
        self._tickets: dict[_Held, "PoolGrant"] = {}
        self._streams: dict[_Held, "PoolGrant"] = {}

    def held(self) -> int:
        """Tickets held and streams relayed, over every worker."""
        return len(self._tickets) + len(self._streams)

    # --- admitting -----------------------------------------------------------------------------
    def admit(self, worker_id: str, admit: Admit,
              answer: Callable[[Union[Admitted, Refused]], None]) -> None:
        """Begin to admit ``admit``; ``answer`` is told once its slot is held, or why not."""
        self._calls[(worker_id, admit.call)] = asyncio.ensure_future(
            self._answered(worker_id, admit, answer))

    async def _answered(self, worker_id: str, admit: Admit,
                        answer: Callable[[Union[Admitted, Refused]], None]) -> None:
        try:
            said: Union[Admitted, Refused] = await self._admitted(worker_id, admit)
        except asyncio.CancelledError:
            said = Refused(admit.call, RefusalReason.UNAVAILABLE, "the request was withdrawn")
        except Exception as exc:  # every refusal travels: the worker answers it
            said = self._refused(admit, exc)
        finally:
            if self._calls.get((worker_id, admit.call)) is asyncio.current_task():
                del self._calls[(worker_id, admit.call)]
        answer(said)

    async def _admitted(self, worker_id: str, admit: Admit) -> Admitted:
        """``admit``'s grant, under a ticket of its own.

        Raises:
            CancelledError: the call was withdrawn (cancelled, or its worker forgotten), even
                while its slot was handed to it: a cancel Python 3.10's ``wait_for`` may swallow.
        """
        loop = asyncio.get_running_loop()
        began = loop.time()
        grant = await self._admission.admit_read(
            ModelRef(admit.model, Mode(admit.mode)), admit.digest, admit.prompt,
            admit.flow.flow() if admit.flow is not None else None, admit.wait_seconds)
        if self._calls.get((worker_id, admit.call)) is not asyncio.current_task():
            grant.settle(Outcome.FAILED)
            raise asyncio.CancelledError
        number = self._next_number()
        self._tickets[(worker_id, number)] = grant
        target = grant.target
        return Admitted(admit.call, number, grant.key, target.base_url, target.proxied,
                        target.headers, grant.predicted_tokens, grant.resend_unsent,
                        loop.time() - began)

    # --- the worker's one-way messages ---------------------------------------------------------
    def release(self, worker_id: str, ticket: int, outcome: Outcome) -> None:
        """``ticket``'s send is over; an unknown or settled ticket is ignored."""
        grant = self._tickets.pop((worker_id, ticket), None)
        if grant is None:
            return
        if outcome is Outcome.STREAMING:
            self._streams[(worker_id, ticket)] = grant
        else:
            self._numbers.discard(ticket)
        grant.settle(outcome)

    def stream_ended(self, worker_id: str, ticket: int) -> None:
        """``ticket``'s streamed reply has ended: its replica is told (a fair room hands its slot
        on). Once; an unknown ticket is ignored."""
        grant = self._streams.pop((worker_id, ticket), None)
        if grant is not None:
            self._numbers.discard(ticket)
            grant.stream_ended()

    def cancel(self, worker_id: str, call: int) -> None:
        """``call``'s client is gone before it was admitted: it leaves its room. A call already
        admitted is released by the worker instead."""
        asking = self._calls.pop((worker_id, call), None)
        if asking is not None:
            asking.cancel()

    def forget(self, worker_id: str) -> int:
        """``worker_id`` is gone: every admit it waits for is withdrawn, every ticket it holds
        released (``FAILED``), every stream it relayed ended. How many tickets and streams it
        held."""
        for _worker, call in [k for k in self._calls if k[0] == worker_id]:
            self.cancel(worker_id, call)
        tickets = [ticket for worker, ticket in self._tickets if worker == worker_id]
        streams = [ticket for worker, ticket in self._streams if worker == worker_id]
        for ticket in tickets:  # once the withdrawn have left: no slot is handed to one of them
            asyncio.get_running_loop().call_soon(self.release, worker_id, ticket, Outcome.FAILED)
        for ticket in streams:
            self.stream_ended(worker_id, ticket)
        return len(tickets) + len(streams)

    # --- helpers -------------------------------------------------------------------------------
    def _next_number(self) -> int:
        """The next ticket number: a uint32, never 0, never one still held."""
        while True:
            self._number = self._number % UINT32_MAX + 1
            if self._number not in self._numbers:
                self._numbers.add(self._number)
                return self._number

    @staticmethod
    def _refused(admit: Admit, exc: Exception) -> Refused:
        """Why ``admit`` has no place, as the worker is told it."""
        if isinstance(exc, NotNow):
            return Refused(admit.call, exc.reason, str(exc), exc.retry_after, exc.reason_code)
        if isinstance(exc, KeyError):
            return Refused(admit.call, RefusalReason.NOT_REGISTERED,
                           str(exc.args[0]) if exc.args else str(exc))
        _LOG.error("admitting request %s for %s failed", admit.request_id or "?", admit.model,
                   exc_info=exc)
        return Refused(admit.call, RefusalReason.UNAVAILABLE, str(exc))
