"""``QuotaGate``: a gateway's door for tenants (D24). A request is admitted only against
allowances the gate holds, leased from the ledger; it never admits without one, so any number
of gates on one ledger never admit more than the limits allow.

Against the coordinator's own ledger, in process (an :class:`ImmediateQuotaSource`), every lease
is exact and immediate: one unit asked when one is needed, the terms read fresh at every
request, and what a request used charged the moment it ends. Against a ledger elsewhere it
leases in chunks, reports what it spent and gives back what it holds idle every
:attr:`QuotaGate.flush_seconds` (:meth:`QuotaGate.run`), and drops what it holds once a lease's
``ttl_seconds`` lapse or the ledger's epoch changes. A ledger it cannot reach leaves it what it
holds; once that is used, requests are refused (``Retry-After: 1``).

Tokens are charged after the reply (a debt model): a request is admitted while the tenant holds
at least one token of allowance, and whatever it used beyond that is charged as debt, so the
overshoot is bounded by the tenant's requests in flight. In process every request prepays its
own token at the ledger (none carried over from another request), so a limit cut live applies to
the very next request; what it did not use is given back when it ends.

Holds: ``Admission`` (one admitted request) and ``QuotaGate``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import random
import time
from typing import Callable, ClassVar, Mapping, Optional

from omnia_infer.inference.serving.quota.source import (
    ImmediateQuotaSource,
    ModelNotAllowed,
    OverQuota,
    QuotaSource,
)
from omnia_infer.inference.serving.quota.terms import (
    Grant,
    LeaseReply,
    LeaseRequest,
    Limit,
    Spent,
    TenantLease,
    TenantTerms,
)
from omnia_infer.inference.serving.quota.usage import Usage

_LOG = logging.getLogger(__name__)
_TOKENS = (Limit.TOKENS_PER_MINUTE, Limit.TOKENS_PER_DAY)


@dataclasses.dataclass
class _Held:
    """What a gate holds of one tenant."""

    terms: Optional[TenantTerms] = None
    requests: int = 0
    tokens: int = 0
    slots: int = 0
    in_flight: int = 0
    #: Spent since the ledger last heard of it (``Spent``'s fields, counted in place).
    requests_spent: int = 0
    refunded: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_tokens: int = 0
    #: When what it holds lapses (a remote ledger's lease only).
    expires: float = math.inf
    #: Admitted a request since the last flush: what it holds is not idle.
    busy: bool = False

    @property
    def spent(self) -> Spent:
        return Spent(self.requests_spent, self.refunded, self.prompt_tokens,
                     self.completion_tokens, self.estimated_tokens)

    def heard(self, spent: Spent, *, sign: int = 1) -> None:
        """``spent`` is on its way to the ledger: it is no longer pending (``sign`` -1: the
        call failed, it is pending again)."""
        self.requests_spent -= sign * spent.requests
        self.refunded -= sign * spent.refunded
        self.prompt_tokens -= sign * spent.prompt_tokens
        self.completion_tokens -= sign * spent.completion_tokens
        self.estimated_tokens -= sign * spent.estimated_tokens


class Admission:
    """One request a tenant's allowances let in: :meth:`end` (or :meth:`refund`) exactly once
    when it is over; any further call does nothing."""

    def __init__(self, gate: "QuotaGate", tenant: str, terms: TenantTerms, slot: bool,
                 prepaid: int = 0) -> None:
        self.tenant = tenant
        self.terms = terms
        self._gate = gate
        self._slot = slot
        self._prepaid = prepaid
        self._ended = False

    def end(self, usage: Optional[Usage]) -> None:
        """It is over: what it used (None: nothing to charge) is charged, its slot freed."""
        if self._ended:
            return
        self._ended = True
        self._gate._end(self.tenant, usage, self._slot, self._prepaid)

    def refund(self) -> None:
        """Serving refused it (not now): the request is given back, then it ends."""
        if self._ended:
            return
        self._gate._held[self.tenant].refunded += 1
        self.end(None)


class QuotaGate:
    """Admits a tenant's request against the allowances it holds, leasing more when out."""

    #: How often a gate on a remote ledger reports and gives back (never in process).
    flush_seconds: ClassVar[float] = 1.0

    def __init__(self, source: QuotaSource, *, gateway_id: str = "local",
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.source = source
        self.gateway_id = gateway_id
        self.exact = isinstance(source, ImmediateQuotaSource)
        self.gateway_epoch = random.SystemRandom().randrange(1, 2 ** 30)
        self._clock = clock
        self._held: dict[str, _Held] = {}
        self._ledger_epoch = 0
        #: Told every reply's usage (``TenantMetrics``).
        self.on_usage: Optional[Callable[[str, Usage], None]] = None
        #: A remote ledger is called once at a time: each lease is built from the counts as
        #: they are when it goes out, and the request it leased for is charged before the
        #: next one goes, so no lease carries counts another has changed (0.18: a gateway
        #: worker leases for many requests at once).
        self._calls = asyncio.Lock()

    def in_flight(self) -> Mapping[str, int]:
        """Each tenant it has seen: its requests admitted and not yet ended."""
        return {tenant: held.in_flight for tenant, held in self._held.items()}

    async def admit(self, tenant: str, model: str) -> Admission:
        """Let one of ``tenant``'s requests for ``model`` in.

        Raises:
            ModelNotAllowed: its terms do not list ``model`` (nothing charged).
            OverQuota: it is out of an allowance the ledger will not extend.
        """
        held = self._held.get(tenant)
        if held is None:
            held = self._held[tenant] = _Held()
        if not self.exact:
            return await self._admit_remote(tenant, model, held)
        assert isinstance(self.source, ImmediateQuotaSource)
        held.terms = self.source.terms_now(tenant)
        terms = self._allowed(tenant, model, held)
        wanted = self._wanted(held, terms, prepay=True)
        prepaid = 0
        if wanted:
            grant = await self._lease(self._asking(tenant, held, wanted))
            # Exactly what was asked, or short: nothing carried over.
            short = [limit for limit, want in wanted.items()
                     if self._granted(grant, limit) < want]
            prepaid = grant.tokens if grant is not None else 0
            if short:
                if grant is not None:
                    self._give_back_grant(tenant, held, grant)
                self._refuse(tenant, grant, short)
        return self._charged(tenant, held, terms, prepaid)

    async def _admit_remote(self, tenant: str, model: str, held: _Held) -> Admission:
        """:meth:`admit` against a ledger elsewhere: what it holds admits at once; a lease, when
        one is wanted, is made once the ledger's last call is over, and the request charged
        before its next one."""
        self._lapse(held)
        if held.terms is not None and not self._wanted(held, held.terms):
            return self._charged(tenant, held, self._allowed(tenant, model, held), 0)
        async with self._calls:
            self._lapse(held)
            if held.terms is None:
                await self._lease(TenantLease(tenant, slots_held=held.slots, spent=held.spent))
            terms = self._allowed(tenant, model, held)
            wanted = self._wanted(held, terms)
            if wanted:
                grant = await self._lease(self._asking(tenant, held, wanted))
                terms = self._allowed(tenant, model, held)  # the lease may bring new terms
                short = list(self._wanted(held, terms))
                if short:
                    self._refuse(tenant, grant, short)
            return self._charged(tenant, held, terms, 0)

    @staticmethod
    def _allowed(tenant: str, model: str, held: _Held) -> TenantTerms:
        """``tenant``'s terms, which must let it use ``model``.

        Raises:
            OverQuota: there are none (the ledger could not be reached).
            ModelNotAllowed: they do not list ``model``.
        """
        terms = held.terms
        if terms is None:
            raise OverQuota(tenant, Limit.UNSPECIFIED, 1)
        if not terms.allows(model):
            raise ModelNotAllowed(tenant, model)
        return terms

    @staticmethod
    def _asking(tenant: str, held: _Held, wanted: Mapping[Limit, int]) -> TenantLease:
        """A lease of what ``wanted`` names, with the counts as they are now."""
        return TenantLease(tenant, want_requests=wanted.get(Limit.REQUESTS_PER_MINUTE, 0),
                           want_tokens=wanted.get(Limit.TOKENS_PER_MINUTE, 0),
                           want_slots=wanted.get(Limit.CONCURRENT, 0), slots_held=held.slots,
                           spent=held.spent)

    @staticmethod
    def _refuse(tenant: str, grant: Optional[Grant], short: list[Limit]) -> None:
        """Raises OverQuota: the limit ``grant`` fell short of, else the first ``short``."""
        limit = grant.short_of if grant is not None and grant.short_of else next(iter(short))
        retry = grant.retry_after_seconds if grant is not None else 0
        raise OverQuota(tenant, limit, max(1, retry))

    def _charged(self, tenant: str, held: _Held, terms: TenantTerms,
                 prepaid: int) -> Admission:
        """One request of ``tenant`` let in: charged to what it holds."""
        if Limit.REQUESTS_PER_MINUTE in terms.limited:
            held.requests -= 1
        held.requests_spent += 1
        held.in_flight += 1
        held.busy = True
        return Admission(self, tenant, terms, Limit.CONCURRENT in terms.limited, prepaid)

    @staticmethod
    def _wanted(held: _Held, terms: TenantTerms, *, prepay: bool = False) -> dict[Limit, int]:
        """What it lacks to admit one request: a unit per limited dimension it holds none of
        (the token dimensions asked for together, as ``TOKENS_PER_MINUTE``); with ``prepay``
        a token whatever it holds."""
        wanted = {}
        if Limit.REQUESTS_PER_MINUTE in terms.limited and held.requests < 1:
            wanted[Limit.REQUESTS_PER_MINUTE] = 1
        if any(limit in terms.limited for limit in _TOKENS) and (prepay or held.tokens < 1):
            wanted[Limit.TOKENS_PER_MINUTE] = 1
        if Limit.CONCURRENT in terms.limited and held.slots <= held.in_flight:
            wanted[Limit.CONCURRENT] = 1
        return wanted

    def _give_back_grant(self, tenant: str, held: _Held, grant: Grant) -> None:
        """In process, an attempt another limit refused: what this lease granted it goes back
        at once, so a refused attempt costs no allowance."""
        held.requests -= grant.requests
        held.tokens -= grant.tokens
        held.slots -= grant.slots
        self._report_now(TenantLease(tenant, slots_held=held.slots, spent=held.spent,
                                     return_requests=grant.requests,
                                     return_tokens=grant.tokens))

    @staticmethod
    def _granted(grant: Optional[Grant], limit: Limit) -> int:
        if grant is None:
            return 0
        if limit is Limit.REQUESTS_PER_MINUTE:
            return grant.requests
        return grant.slots if limit is Limit.CONCURRENT else grant.tokens

    def _end(self, tenant: str, usage: Optional[Usage], slot: bool, prepaid: int = 0) -> None:
        held = self._held[tenant]
        held.in_flight -= 1
        used = usage.total if usage is not None else 0
        if usage is not None:
            held.tokens -= min(held.tokens, usage.total)
            if usage.estimated:
                held.estimated_tokens += usage.total
            else:
                held.prompt_tokens += usage.prompt_tokens
                held.completion_tokens += usage.completion_tokens
            if self.on_usage is not None:
                self.on_usage(tenant, usage)
        if not self.exact:
            return
        if slot:
            held.slots = max(0, held.slots - 1)
        unused = min(prepaid - min(prepaid, used), held.tokens)
        held.tokens -= unused
        self._report_now(TenantLease(tenant, slots_held=held.slots, spent=held.spent,
                                     return_tokens=unused))

    # --- the ledger ------------------------------------------------------------------------------
    async def _lease(self, lease: TenantLease) -> Optional[Grant]:
        """One tenant's lease call; its grant, None when the ledger could not be reached."""
        if self.exact:
            return self._report_now(lease)
        sent_at = self._clock()
        # What it reports spent leaves the pending counts before the call is awaited, so a
        # lease made meanwhile (another request of the tenant) never reports it a second time.
        self._sent(lease)
        try:
            reply = await self.source.lease(self._request((lease,)))
        except Exception as exc:  # a ledger out of reach: keep what is held
            self._unsent(lease)
            _LOG.warning("quota ledger unreachable: %s", exc)
            return None
        return self._apply(reply, sent_at).get(lease.tenant)

    def _report_now(self, lease: TenantLease) -> Optional[Grant]:
        assert isinstance(self.source, ImmediateQuotaSource)
        reply = self.source.lease_now(self._request((lease,)))
        self._sent(lease)
        return self._apply(reply, self._clock()).get(lease.tenant)

    def _request(self, leases: tuple[TenantLease, ...]) -> LeaseRequest:
        return LeaseRequest(self.gateway_id, self.gateway_epoch, leases)

    def _sent(self, lease: TenantLease) -> None:
        """``lease`` is on its way: what it reports spent is no longer pending."""
        self._held[lease.tenant].heard(lease.spent)

    def _unsent(self, lease: TenantLease) -> None:
        """``lease`` never reached the ledger: what it reported spent is pending again."""
        self._held[lease.tenant].heard(lease.spent, sign=-1)

    def _apply(self, reply: LeaseReply, sent_at: float) -> dict[str, Grant]:
        """Take in a reply: another ledger epoch drops everything held first."""
        if self._ledger_epoch and reply.ledger_epoch != self._ledger_epoch:
            for held in self._held.values():
                held.requests = held.tokens = held.slots = 0
        self._ledger_epoch = reply.ledger_epoch
        grants = {}
        for grant in reply.grants:
            held = self._held.setdefault(grant.tenant, _Held())
            if grant.terms is not None:
                held.terms = grant.terms
            held.requests += grant.requests
            held.tokens += grant.tokens
            held.slots += grant.slots
            if not self.exact:
                held.expires = sent_at + reply.ttl_seconds
            grants[grant.tenant] = grant
        return grants

    def _lapse(self, held: _Held) -> None:
        """A remote lease not renewed in time: the ledger has forfeited what it held."""
        if self._clock() >= held.expires:
            held.requests = held.tokens = held.slots = 0
            held.expires = math.inf

    async def flush(self) -> None:
        """Remote only: report what was spent, give back slots not in use, and give back the
        allowances of a tenant idle since the last flush; renews every lease it lists. Once
        the ledger's last call is over (as a lease waits)."""
        async with self._calls:
            await self._flush()

    async def _flush(self) -> None:
        leases = []
        for tenant, held in list(self._held.items()):
            self._lapse(held)
            idle = not held.busy and held.in_flight == 0
            nothing = held.requests == held.tokens == held.slots == held.in_flight == 0 \
                and held.spent == Spent()
            if nothing:
                continue
            leases.append(TenantLease(tenant, slots_held=held.in_flight, spent=held.spent,
                                      return_requests=held.requests if idle else 0,
                                      return_tokens=held.tokens if idle else 0))
            if idle:
                held.requests = held.tokens = 0
            held.slots = min(held.slots, held.in_flight)
            held.busy = False
        if not leases:
            return
        sent_at = self._clock()
        for lease in leases:
            self._sent(lease)
        try:
            reply = await self.source.lease(self._request(tuple(leases)))
        except BaseException:
            for lease in leases:
                self._unsent(lease)
            raise
        self._apply(reply, sent_at)

    async def run(self) -> None:
        """Remote only: :meth:`flush` every :attr:`flush_seconds` until cancelled."""
        while True:
            await asyncio.sleep(self.flush_seconds)
            try:
                await self.flush()
            except Exception as exc:  # a ledger out of reach: try again next time
                _LOG.warning("quota ledger unreachable: %s", exc)
