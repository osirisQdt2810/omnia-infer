"""``quota.v1``'s values: wire round trips with enums by name, ``allows()`` globs, ``rank``."""

from __future__ import annotations

import pytest

from omnia_infer.core.contracts.quota.terms import (
    QUOTA_WIRE,
    Grant,
    LeaseReply,
    LeaseRequest,
    Limit,
    Priority,
    QuotaPaths,
    Spent,
    TenantLease,
    TenantTerms,
)
from omnia_infer.core.home.tables.tenants import TenantPolicy


def test_terms_of_a_policy_name_only_its_limited_dimensions():
    terms = TenantTerms.of("team-a", TenantPolicy(weight=2.0, priority="high",
                                                  requests_per_minute=60, tokens_per_day=9,
                                                  models=("qwen*",)))
    assert terms == TenantTerms("team-a", 2.0, Priority.HIGH, ("qwen*",),
                                (Limit.REQUESTS_PER_MINUTE, Limit.TOKENS_PER_DAY))
    assert TenantTerms.of("b", TenantPolicy()).limited == ()


@pytest.mark.parametrize(("models", "model", "allowed"), [
    ((), "anything", True),
    (("qwen*",), "qwen3-4b", True),
    (("qwen*",), "llama", False),
    (("a", "whisper-?"), "whisper-s", True),
    (("Qwen*",), "qwen3", False),
])
def test_allows_matches_globs_case_sensitively(models, model, allowed):
    assert TenantTerms("t", models=models).allows(model) is allowed


def test_rank_puts_high_first_and_unspecified_with_normal():
    assert [p.rank for p in (Priority.HIGH, Priority.NORMAL, Priority.UNSPECIFIED,
                             Priority.LOW)] == [0, 1, 1, 2]


def test_a_lease_round_trips_with_enums_by_name():
    request = LeaseRequest("gw-1", 7, (TenantLease("a", 1, 2, 3, 4, Spent(5, 1, 10, 20, 3), 6,
                                                   7),))
    assert QUOTA_WIRE.loads(LeaseRequest, QUOTA_WIRE.dumps(request)) == request
    reply = LeaseReply(9, 10.0, (Grant("a", TenantTerms("a", 1.0, Priority.LOW, ("m",),
                                                        (Limit.CONCURRENT,)), 1, 2, 0,
                                       Limit.CONCURRENT, 1),))
    encoded = QUOTA_WIRE.encode(reply)
    assert encoded["grants"][0]["short_of"] == "LIMIT_CONCURRENT"
    assert encoded["grants"][0]["terms"]["priority"] == "PRIORITY_LOW"
    assert QUOTA_WIRE.decode(LeaseReply, encoded) == reply
    assert QuotaPaths.LEASE == "/omnia.quota.v1.Quota/Lease"


def test_spent_counts_every_kind_of_token():
    assert Spent(2, 1, 2, 4, 4).tokens == 10
