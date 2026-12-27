"""``QuotaLedger``: grants and partials, remote chunks, debt, slots across gateways, holdings
that lapse, both epochs, live policy changes, and the books per UTC day."""

from __future__ import annotations

from omnia_infer.coordinator.quota.ledger import QuotaLedger, TenantUsage
from omnia_infer.core.contracts.quota.terms import (
    LeaseRequest,
    Limit,
    Spent,
    TenantLease,
    TenantTerms,
)
from omnia_infer.core.home.tables.tenants import TenancySettings, TenantPolicy

DAY = 86400


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _ledger(policy: TenantPolicy, **kwargs):
    clock, wall = Clock(1000.0), Clock(DAY * 20000 + 3600.0)
    ledger = QuotaLedger(TenancySettings(TenantPolicy(), {"a": policy}), epoch=9,
                         monotonic=clock, wall=wall, **kwargs)
    return ledger, clock, wall


def _lease(ledger, *, gateway="g1", epoch=1, exact=True, **fields):
    reply = ledger.lease_now(LeaseRequest(gateway, epoch, (TenantLease("a", **fields),)),
                             exact=exact)
    assert reply.ledger_epoch == 9 and reply.ttl_seconds == QuotaLedger.lease_ttl_seconds
    [grant] = reply.grants
    return grant


def test_an_exact_lease_grants_what_is_wanted_then_a_partial():
    ledger, _clock, _wall = _ledger(TenantPolicy(requests_per_minute=5))
    grant = _lease(ledger, want_requests=3)
    assert (grant.requests, grant.short_of, grant.retry_after_seconds) == (3, Limit.UNSPECIFIED,
                                                                         0)
    assert grant.terms == TenantTerms.of("a", TenantPolicy(requests_per_minute=5))
    grant = _lease(ledger, want_requests=3)
    assert (grant.requests, grant.short_of, grant.retry_after_seconds) == (
        2, Limit.REQUESTS_PER_MINUTE, 12)


def test_a_remote_lease_is_at_least_a_twentieth_of_a_minute():
    ledger, _clock, _wall = _ledger(TenantPolicy(requests_per_minute=120,
                                                 tokens_per_minute=1000))
    grant = _lease(ledger, exact=False, want_requests=1, want_tokens=1)
    assert (grant.requests, grant.tokens) == (6, 50)


def test_unlimited_dimensions_grant_nothing_and_refuse_nothing():
    ledger, _clock, _wall = _ledger(TenantPolicy())
    grant = _lease(ledger, want_requests=1, want_tokens=1, want_slots=1)
    assert (grant.requests, grant.tokens, grant.slots, grant.short_of) == (
        0, 0, 0, Limit.UNSPECIFIED)
    assert grant.terms.limited == ()


def test_tokens_spent_beyond_the_lease_are_debt():
    ledger, clock, _wall = _ledger(TenantPolicy(tokens_per_minute=600, tokens_per_day=10000))
    assert _lease(ledger, want_tokens=1).tokens == 1
    grant = _lease(ledger, want_tokens=1, spent=Spent(1, 0, 600, 100))
    assert grant.short_of is Limit.TOKENS_PER_MINUTE and grant.retry_after_seconds == 11
    view = ledger.view("a")
    assert view["tokens_left"] == -100 and view["tokens_left_today"] == 10000 - 700
    clock.now += 11
    assert _lease(ledger, want_tokens=1).tokens == 1


def test_returned_allowances_are_given_back_but_never_more_than_held():
    ledger, _clock, _wall = _ledger(TenantPolicy(requests_per_minute=60))
    _lease(ledger, exact=False, want_requests=1)
    assert ledger.view("a")["requests_left"] == 57
    _lease(ledger, exact=False, return_requests=10)
    assert ledger.view("a")["requests_left"] == 60


def test_slots_are_capped_across_gateways_and_lapse_after_the_ttl():
    ledger, clock, _wall = _ledger(TenantPolicy(concurrent=3))
    assert _lease(ledger, gateway="g1", exact=False, want_slots=2).slots == 2
    grant = _lease(ledger, gateway="g2", exact=False, want_slots=2)
    assert (grant.slots, grant.short_of, grant.retry_after_seconds) == (1, Limit.CONCURRENT, 1)
    _lease(ledger, gateway="g2", exact=False, slots_held=1)  # renews g2's lease
    clock.now += QuotaLedger.lease_ttl_seconds - 1
    _lease(ledger, gateway="g2", exact=False, slots_held=1)
    clock.now += 1
    assert ledger.view("a")["slots_held"] == 1  # g1 lapsed: its slots are back
    assert _lease(ledger, gateway="g3", exact=False, want_slots=5).slots == 2


def test_a_gateway_gives_slots_back_by_holding_fewer():
    ledger, _clock, _wall = _ledger(TenantPolicy(concurrent=2))
    _lease(ledger, want_slots=2)
    _lease(ledger, slots_held=1)
    assert ledger.view("a")["slots_held"] == 1
    _lease(ledger, slots_held=5)  # never more than it was granted
    assert ledger.view("a")["slots_held"] == 1


def test_a_new_gateway_epoch_drops_what_its_last_run_held():
    ledger, _clock, _wall = _ledger(TenantPolicy(concurrent=1, requests_per_minute=60))
    _lease(ledger, epoch=1, want_slots=1, want_requests=1)
    assert _lease(ledger, epoch=2, want_slots=1).slots == 1
    grant = _lease(ledger, epoch=2, spent=Spent(requests=1))  # never leased by this run: charged
    assert grant.requests == 0 and ledger.view("a")["requests_left"] == 58


def test_an_unknown_tenant_has_the_defaults():
    clock = Clock(0.0)
    ledger = QuotaLedger(TenancySettings(TenantPolicy(requests_per_minute=1)), monotonic=clock)
    reply = ledger.lease_now(LeaseRequest("g", 1, (TenantLease("who", want_requests=2),)))
    assert reply.grants[0].requests == 1 and 0 < ledger.epoch < 2 ** 30
    assert ledger.tenants() == ["who"]


def test_update_keeps_levels_clamped_and_adds_or_drops_buckets():
    ledger, _clock, _wall = _ledger(TenantPolicy(requests_per_minute=60))
    _lease(ledger, want_requests=10)
    ledger.update(TenancySettings(TenantPolicy(), {"a": TenantPolicy(requests_per_minute=40,
                                                                      concurrent=1)}))
    view = ledger.view("a")
    assert view["requests_left"] == 40 and ledger.policy("a").concurrent == 1
    assert _lease(ledger, want_slots=1).slots == 1
    ledger.update(TenancySettings(TenantPolicy()))
    assert ledger.view("a")["requests_left"] is None
    assert _lease(ledger, want_requests=1).terms.limited == ()


def test_on_lease_counts_outcomes():
    ledger, _clock, _wall = _ledger(TenantPolicy(requests_per_minute=2))
    outcomes = []
    ledger.on_lease = outcomes.append
    _lease(ledger)
    _lease(ledger, want_requests=1)
    _lease(ledger, want_requests=2)
    _lease(ledger, want_requests=1)
    assert outcomes == ["granted", "partial", "refused"]


def test_usage_is_booked_per_utc_day_and_pruned_after_31_days():
    old = {"a": {"2024-08-01": TenantUsage(requests=4), "2024-10-03": TenantUsage(
        requests=1, prompt_tokens=10, refused={"concurrent": 1})}}
    ledger, _clock, wall = _ledger(TenantPolicy(tokens_per_day=100), books=old)
    old["a"]["2024-10-03"].requests = 99  # the ledger kept its own copy
    _lease(ledger, spent=Spent(2, 1, 30, 20, 5))
    assert ledger.view("a")["tokens_left_today"] == 45
    books = ledger.books()
    assert set(books["a"]) == {"2024-10-03", "2024-10-04"}
    assert books["a"]["2024-10-04"] == TenantUsage(2, 1, 30, 20, 5)
    assert books["a"]["2024-10-03"].requests == 1
    wall.now += DAY
    _lease(ledger, want_tokens=200)
    assert ledger.books()["a"]["2024-10-05"].refused == {"tokens_per_day": 1}


def test_the_books_carry_today_s_tokens_into_the_daily_allowance():
    books = {"a": {"2024-10-04": TenantUsage(prompt_tokens=60)}}
    ledger, _clock, _wall = _ledger(TenantPolicy(tokens_per_day=100), books=books)
    assert _lease(ledger, want_tokens=50).tokens == 40


def test_a_usage_day_reads_back_ignoring_unknown_keys():
    assert TenantUsage.of({"requests": 3, "future": 1}) == TenantUsage(requests=3)


def test_a_return_after_midnight_never_refunds_today_s_allowance():
    """Tokens a day's allowance funded go back only to that day (CodeRabbit, #58)."""
    ledger, clock, wall = _ledger(TenantPolicy(tokens_per_day=5))
    wall.now = DAY * 20001 - 30  # 23:59:30 UTC
    assert _lease(ledger, gateway="g1", want_tokens=5).tokens == 5
    wall.now += 60  # the next UTC day
    assert _lease(ledger, gateway="g2", want_tokens=5).tokens == 5
    _lease(ledger, gateway="g1", return_tokens=5)  # yesterday's grant, unused
    assert ledger.view("a")["tokens_left_today"] == 0
    assert _lease(ledger, gateway="g3", want_tokens=1).tokens == 0
    _lease(ledger, gateway="g2", return_tokens=5)  # today's: refunded
    assert ledger.view("a")["tokens_left_today"] == 5


def test_an_exhausted_day_reads_as_zero_left_before_any_lease_too():
    books = {"a": {"2024-10-04": TenantUsage(prompt_tokens=100)}}
    ledger, _clock, _wall = _ledger(TenantPolicy(tokens_per_day=100), books=books)
    assert ledger.view("a")["tokens_left_today"] == 0
    _lease(ledger)
    assert ledger.view("a")["tokens_left_today"] == 0


def test_a_gateway_forgotten_drops_what_it_held_at_once():
    """A worker that exited (0.18): its slots come back and its allowances are forfeited now,
    not when its lease would lapse."""
    ledger, _clock, _wall = _ledger(TenantPolicy(concurrent=2, requests_per_minute=60))
    assert _lease(ledger, gateway="gw-0", exact=False, want_slots=2, want_requests=1).slots == 2
    assert _lease(ledger, gateway="gw-1", exact=False, want_slots=1).slots == 0
    assert ledger.forget("gw-0") == 1 and ledger.forget("gw-0") == 0
    assert _lease(ledger, gateway="gw-1", exact=False, want_slots=1).slots == 1
    assert ledger.view("a")["slots_held"] == 1
