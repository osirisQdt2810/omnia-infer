"""``NotNow``: each refusal says itself what it is called on the line, and what the client is
told."""

from __future__ import annotations

import pytest

from omnia_infer.client.errors import ErrorCode
from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.contracts.admission.refusals import (
    REFUSALS,
    DevicesInUse,
    Displaced,
    EnsureRefused,
    InsufficientMemory,
    LoadTimeout,
    NotNow,
    QueueFull,
    RefusalReason,
    Saturated,
)
from omnia_infer.core.errors import retry_after_of

REF = ModelRef("m", Mode.GPU)


@pytest.mark.parametrize("refusal, status, code, message, retry_after, extra", [
    (QueueFull("no place"), 503, ErrorCode.QUEUE_FULL, "no place", 5, {}),
    (Displaced("its place went"), 429, ErrorCode.QUEUE_FULL, "its place went", 5,
     {"reason": "fair_share"}),
    (LoadTimeout("not loaded within 3s"), 503, ErrorCode.MODEL_NOT_READY,
     "'m' is still loading: not loaded within 3s", 15,
     {"model": "m", "mode": "gpu", "missing": "load"}),
    (Saturated("all full", 7), 429, ErrorCode.QUEUE_FULL, "all full", 7,
     {"reason": "saturated"}),
    (InsufficientMemory("nvidia:0 is short"), 503, ErrorCode.GPU_UNAVAILABLE,
     "nvidia:0 is short", 120, {"reason_code": "insufficient_memory"}),
    (DevicesInUse("taken"), 503, ErrorCode.GPU_UNAVAILABLE, "taken", 120,
     {"reason_code": "in_use_by_another_user"}),
    (EnsureRefused("no seat"), 503, ErrorCode.ENGINE_BUSY, "'m' cannot start right now: no seat",
     15, {}),
], ids=lambda value: type(value).__name__ if isinstance(value, NotNow) else "")
def test_what_the_client_is_told(refusal, status, code, message, retry_after, extra):
    failure = refusal.failure(REF)
    assert (failure.status, failure.code, failure.message) == (status, code, message)
    assert retry_after_of(failure) == retry_after and failure.extra == extra


def test_each_comes_back_from_the_line_as_it_was_raised():
    """All but the two that are nobody's "not now": a model with no pool, and a fault."""
    assert set(REFUSALS) == set(RefusalReason) - {
        RefusalReason.UNSPECIFIED, RefusalReason.NOT_REGISTERED, RefusalReason.UNAVAILABLE}
    for reason, refusal in REFUSALS.items():
        raised = refusal("why", 9)
        assert (raised.reason, str(raised), raised.retry_after) == (reason, "why", 9)
