"""``QuotaGate``: in process every lease is exact (one unit when one is needed, the terms read
fresh); refusals per dimension carry their retry-after; a disallowed model costs nothing;
``refund`` gives the request back and ``end`` happens once; against a remote ledger it leases
in chunks, batches what was spent and flushes it, and keeps what it holds when the ledger is out
of reach."""

from __future__ import annotations

import pytest

from omnia_infer.core.home.tenants import TenancySettings, TenantPolicy
from omnia_infer.inference.serving.ledger import QuotaLedger
from omnia_infer.inference.serving.quota.gate import QuotaGate
from omnia_infer.inference.serving.quota.source import ModelNotAllowed, OverQuota, QuotaSource
from omnia_infer.inference.serving.quota.terms import Limit
from omnia_infer.inference.serving.quota.usage import Usage


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


WALL = 86400 * 20000 + 3600.0


def _ledger(clock, **policy) -> QuotaLedger:
    settings = TenancySettings(TenantPolicy(), {"a": TenantPolicy(**policy)})
    return QuotaLedger(settings, epoch=5, monotonic=clock, wall=lambda: WALL)


class Remote(QuotaSource):
    """A ledger elsewhere: every lease answered by ``lease_now(exact=False)``."""

    def __init__(self, ledger: QuotaLedger) -> None:
        self.ledger = ledger
        self.calls = []
        self.down = False

    async def lease(self, request):
        if self.down:
            raise ConnectionError("unreachable")
        self.calls.append(request)
        return self.ledger.lease_now(request, exact=False)


async def test_exact_leases_exactly_what_it_needs():
    clock = Clock()
    ledger = _ledger(clock, requests_per_minute=3)
    gate = QuotaGate(ledger, clock=clock)
    admitted = [await gate.admit("a", "m") for _ in range(3)]
    with pytest.raises(OverQuota) as refused:
        await gate.admit("a", "m")
    assert refused.value.limit is Limit.REQUESTS_PER_MINUTE and refused.value.retry_after == 20
    assert gate.in_flight() == {"a": 3}
    for admission in admitted:
        admission.end(None)
    assert gate.in_flight() == {"a": 0}
    assert ledger.view("a")["today"]["requests"] == 3
    clock.now += 20
    await gate.admit("a", "m")


async def test_an_unlimited_tenant_is_always_admitted_and_booked():
    clock = Clock()
    ledger = _ledger(clock)
    gate = QuotaGate(ledger, clock=clock)
    for _ in range(50):
        (await gate.admit("b", "m")).end(Usage(10, 5))
    assert ledger.view("b")["today"]["prompt_tokens"] == 500


async def test_a_disallowed_model_costs_nothing():
    clock = Clock()
    ledger = _ledger(clock, requests_per_minute=1, models=("qwen*",))
    gate = QuotaGate(ledger, clock=clock)
    with pytest.raises(ModelNotAllowed):
        await gate.admit("a", "llama")
    assert ledger.view("a")["requests_left"] == 1
    (await gate.admit("a", "qwen3")).end(None)


async def test_tokens_are_charged_after_the_reply_as_debt():
    clock = Clock()
    ledger = _ledger(clock, tokens_per_minute=600)
    gate = QuotaGate(ledger, clock=clock)
    first = await gate.admit("a", "m")
    second = await gate.admit("a", "m")  # admitted on the token the first one holds
    first.end(Usage(500, 300))
    second.end(Usage(100, 0, estimated=True))
    assert ledger.view("a")["tokens_left"] == -300
    with pytest.raises(OverQuota) as refused:
        await gate.admit("a", "m")
    assert refused.value.limit is Limit.TOKENS_PER_MINUTE
    assert refused.value.retry_after == 31
    today = ledger.view("a")["today"]
    assert (today["prompt_tokens"], today["completion_tokens"], today["estimated_tokens"]) == \
        (500, 300, 100)


async def test_a_daily_limit_refuses_until_midnight():
    clock = Clock()
    ledger = _ledger(clock, tokens_per_day=100)
    gate = QuotaGate(ledger, clock=clock)
    (await gate.admit("a", "m")).end(Usage(100, 50))
    with pytest.raises(OverQuota) as refused:
        await gate.admit("a", "m")
    assert refused.value.limit is Limit.TOKENS_PER_DAY
    assert refused.value.retry_after == 23 * 3600


async def test_concurrency_is_freed_at_the_end_and_refund_gives_the_request_back():
    clock = Clock()
    ledger = _ledger(clock, concurrent=2, requests_per_minute=2)
    gate = QuotaGate(ledger, clock=clock)
    one, two = await gate.admit("a", "m"), await gate.admit("a", "m")
    assert ledger.view("a")["slots_held"] == 2
    one.refund()
    one.refund()
    one.end(None)
    assert ledger.view("a")["slots_held"] == 1
    assert ledger.view("a")["requests_left"] == 1
    third = await gate.admit("a", "m")
    with pytest.raises(OverQuota) as refused:
        await gate.admit("a", "m")
    assert refused.value.limit in (Limit.CONCURRENT, Limit.REQUESTS_PER_MINUTE)
    two.end(None)
    third.end(None)
    assert gate.in_flight() == {"a": 0}
    assert ledger.view("a")["today"]["refunded"] == 1


async def test_on_usage_is_told_every_reply():
    clock = Clock()
    gate = QuotaGate(_ledger(clock), clock=clock)
    seen = []
    gate.on_usage = lambda tenant, usage: seen.append((tenant, usage))
    (await gate.admit("a", "m")).end(Usage(1, 2))
    (await gate.admit("a", "m")).end(None)
    assert seen == [("a", Usage(1, 2))]


async def test_remote_leases_in_chunks_and_batches_what_it_spent():
    clock = Clock()
    ledger = _ledger(clock, requests_per_minute=100)
    remote = Remote(ledger)
    gate = QuotaGate(remote, gateway_id="gw-1", clock=clock)
    for _ in range(5):
        (await gate.admit("a", "m")).end(Usage(3, 4))
    assert len(remote.calls) == 2  # the terms, then one chunk of 5
    assert ledger.view("a")["requests_left"] == 95
    assert ledger.view("a")["today"]["requests"] == 0
    await gate.flush()
    today = ledger.view("a")["today"]
    assert today["requests"] == 5 and today["prompt_tokens"] == 15
    await gate.flush()  # idle since: what it holds is given back
    assert ledger.view("a")["requests_left"] == 95


async def test_remote_keeps_what_it_holds_when_the_ledger_is_out_of_reach():
    clock = Clock()
    ledger = _ledger(clock, requests_per_minute=40)
    remote = Remote(ledger)
    gate = QuotaGate(remote, gateway_id="gw-1", clock=clock)
    (await gate.admit("a", "m")).end(None)  # a chunk of 2: one left
    remote.down = True
    (await gate.admit("a", "m")).end(None)
    with pytest.raises(OverQuota) as refused:
        await gate.admit("a", "m")
    assert refused.value.retry_after == 1
    with pytest.raises(ConnectionError):
        await gate.flush()
    remote.down = False
    await gate.flush()
    assert ledger.view("a")["today"]["requests"] == 2


async def test_remote_drops_what_it_holds_once_the_lease_lapses_or_the_ledger_restarts():
    clock = Clock()
    ledger = _ledger(clock, requests_per_minute=100)
    remote = Remote(ledger)
    gate = QuotaGate(remote, gateway_id="gw-1", clock=clock)
    (await gate.admit("a", "m")).end(None)
    assert gate._held["a"].requests == 4
    clock.now += QuotaLedger.lease_ttl_seconds
    gate._lapse(gate._held["a"])
    assert gate._held["a"].requests == 0
    (await gate.admit("a", "m")).end(None)
    remote.ledger = _ledger(clock, requests_per_minute=100)
    remote.ledger.epoch = 6
    await gate.flush()
    assert gate._held["a"].requests == 0


async def test_an_unknown_tenant_with_no_ledger_is_refused():
    remote = Remote(_ledger(Clock()))
    remote.down = True
    gate = QuotaGate(remote, gateway_id="gw-1")
    with pytest.raises(OverQuota) as refused:
        await gate.admit("a", "m")
    assert refused.value.limit is Limit.UNSPECIFIED and refused.value.retry_after == 1


async def test_in_process_a_live_cut_applies_to_the_very_next_request():
    """Every in-process request prepays its own token, so a token held by a request still
    running never lets another in past a lowered limit (CodeRabbit, #58)."""
    clock = Clock()
    ledger = _ledger(clock, tokens_per_day=100)
    gate = QuotaGate(ledger, clock=clock)
    (await gate.admit("a", "m")).end(Usage(60, 30))
    running = await gate.admit("a", "m")
    ledger.update(TenancySettings(TenantPolicy(), {"a": TenantPolicy(tokens_per_day=90)}))
    with pytest.raises(OverQuota) as refused:
        await gate.admit("a", "m")
    assert refused.value.limit is Limit.TOKENS_PER_DAY
    running.end(None)


async def test_a_prepaid_token_a_request_did_not_use_is_given_back():
    clock = Clock()
    ledger = _ledger(clock, tokens_per_minute=60)
    gate = QuotaGate(ledger, clock=clock)
    for _ in range(5):
        (await gate.admit("a", "m")).end(None)  # speech or images: no tokens
    assert ledger.view("a")["tokens_left"] == 60
    (await gate.admit("a", "m")).end(Usage(10, 0))
    assert ledger.view("a")["tokens_left"] == 50


async def test_an_attempt_another_limit_refuses_gives_its_grant_back():
    """In process, a token (or a request) granted to an attempt the slot check then refuses
    goes back at once: a refused attempt costs nothing (CodeRabbit, #58)."""
    clock = Clock()
    ledger = _ledger(clock, tokens_per_day=3, concurrent=1, requests_per_minute=10)
    gate = QuotaGate(ledger, clock=clock)
    running = await gate.admit("a", "m")
    for _ in range(2):
        with pytest.raises(OverQuota) as refused:
            await gate.admit("a", "m")
        assert refused.value.limit is Limit.CONCURRENT
    assert ledger.view("a")["requests_left"] == 9
    running.end(Usage(1, 0))
    assert ledger.view("a")["tokens_left_today"] == 2
    (await gate.admit("a", "m")).end(Usage(1, 0))
    assert ledger.view("a")["tokens_left_today"] == 1


async def test_leases_in_flight_at_once_report_what_was_spent_once():
    """Two of a tenant's requests leasing at once from a ledger elsewhere (a gateway worker,
    0.18): what was spent is reported by one of them, never by both, and never goes below zero;
    a call that fails leaves it to the next."""
    import asyncio

    clock = Clock()
    ledger = _ledger(clock, requests_per_minute=600)
    reported = []

    class Slow(Remote):
        async def lease(self, request):
            await asyncio.sleep(0)
            reply = await super().lease(request)  # a call the ledger never took reports nothing
            for lease in request.tenants:
                assert lease.spent.requests >= 0
                reported.append(lease.spent.requests)
            return reply

    remote = Slow(ledger)
    gate = QuotaGate(remote, gateway_id="gw-0", clock=clock)
    first = await gate.admit("a", "m")
    first.end(None)
    admitted = await asyncio.gather(*(gate.admit("a", "m") for _ in range(40)))
    for admission in admitted:
        admission.end(None)
    remote.down = True
    with pytest.raises(ConnectionError):
        await gate.flush()
    remote.down = False
    await gate.flush()
    assert sum(reported) == 41
    assert ledger.books()["a"]  # booked: 41 requests, each once
    [day] = ledger.books()["a"].values()
    assert day.requests == 41


async def test_concurrent_admits_never_hold_more_slots_than_the_limit():
    """Six requests of a tenant limited to two at once, all leasing at once from a ledger
    elsewhere (a gateway worker, 0.18): two are let in, four refused; a lease never carries a
    count another one changed (the ledger would forget a slot it granted)."""
    import asyncio

    clock = Clock()
    ledger = _ledger(clock, concurrent=2)

    class Slow(Remote):
        async def lease(self, request):
            await asyncio.sleep(0)
            return await super().lease(request)

    gate = QuotaGate(Slow(ledger), gateway_id="gw-0", clock=clock)
    tries = await asyncio.gather(*(gate.admit("a", "m") for _ in range(6)),
                                 return_exceptions=True)
    admitted = [t for t in tries if not isinstance(t, BaseException)]
    refused = [t for t in tries if isinstance(t, OverQuota)]
    assert len(admitted) == 2 and len(refused) == 4
    assert {r.limit for r in refused} == {Limit.CONCURRENT}
    assert ledger.view("a")["slots_held"] == 2
    admitted[0].end(None)
    await gate.flush()
    assert ledger.view("a")["slots_held"] == 1
    assert not isinstance(await gate.admit("a", "m"), BaseException)


async def test_remote_new_terms_a_lease_brings_apply_to_the_request_that_asked_for_it():
    """Review: the model is checked against the terms the lease returned, not those held
    before it: a model the new terms forbid is never admitted, even once."""
    clock = Clock()
    ledger = _ledger(clock, requests_per_minute=100)
    remote = Remote(ledger)
    gate = QuotaGate(remote, gateway_id="gw-1", clock=clock)
    first = await gate.admit("a", "m")
    first.end(Usage(1, 1))
    ledger.update(TenancySettings(TenantPolicy(), {"a": TenantPolicy(
        requests_per_minute=100, models=("other",))}))
    leases = len(remote.calls)
    for _ in range(10):  # what it held runs out: the next lease brings the new terms
        try:
            (await gate.admit("a", "m")).end(Usage(1, 1))
        except ModelNotAllowed:
            break
        assert len(remote.calls) == leases  # only from what it held before
    assert len(remote.calls) == leases + 1  # the request that leased was refused
    with pytest.raises(ModelNotAllowed):
        await gate.admit("a", "m")
