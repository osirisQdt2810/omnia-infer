"""``Quota``, under tenancy: a request is admitted through the quota gate for its
token's tenant, forwarded with its flow, and charged once it is over (a JSON reply at once, a
stream by its tap); a refusal from serving gives the request back; over a limit is 429
``rate_limited``, a model the tenant may not use 403, a displaced request 429 ``queue_full``
``fair_share``. Without tenancy there is no such step, and every request goes straight on."""

from __future__ import annotations

import dataclasses
import json

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.quota.ledger import QuotaLedger
from omnia_infer.core.contracts.admission.flow import Flow
from omnia_infer.core.contracts.admission.refusals import Displaced, QueueFull
from omnia_infer.core.errors import Forbidden
from omnia_infer.core.failures import (
    DisplacedFailure,
    QueueFullFailure,
    RateLimited,
)
from omnia_infer.core.home.tables.tenants import TenancySettings, TenantPolicy
from omnia_infer.core.telemetry import MetricRegistry, RequestContext
from omnia_infer.gateway.metrics import GatewayMetrics
from omnia_infer.gateway.pipeline.exchange import Forwarded, UpstreamCall
from omnia_infer.gateway.quota.gate import QuotaGate
from omnia_infer.gateway.quota.metrics import TenantMetrics
from omnia_infer.gateway.quota.usage import UsageTap
from tests.fakes.asking import way_to
from tests.gateway.pipeline.test_pipeline import OneModel

REF = ModelRef("qwen3", Mode.GPU)
CHAT = UpstreamCall("text", "POST", "/v1/chat/completions", b'{"model": "qwen3"}' + b" " * 400,
                    counts_tokens=True)
SPEECH = dataclasses.replace(CHAT, kind="tts", counts_tokens=False)


class Reply:
    def __init__(self, body=b"", content_type="application/json"):
        self.content = body
        self.headers = {"content-type": content_type}


class Answering:
    """What a model does with a request: answers, or refuses with ``raises``."""

    def __init__(self, reply=None, raises=None):
        self.reply = reply or Reply(json.dumps({"usage": {"prompt_tokens": 7,
                                                          "completion_tokens": 3}}).encode())
        self.raises = raises
        self.calls = []

    async def __call__(self, exchange, onward=None):
        self.calls.append(exchange.flow)
        if self.raises is not None:
            raise self.raises
        return Forwarded(self.reply, "its place")


def _pipeline(answering, policy=None, quota=True):
    registry = MetricRegistry()
    policy = policy or TenantPolicy()
    ledger = QuotaLedger(TenancySettings(TenantPolicy(), {"team-a": policy}))
    gate = QuotaGate(ledger) if quota else None
    tenants = TenantMetrics(registry, gate) if gate is not None else None
    pipeline = way_to(answering, OneModel(REF), GatewayMetrics(registry, "t"), quota=gate,
                      tenant_metrics=tenants)
    return pipeline, ledger, gate, registry


@pytest.fixture
def tenant():
    context, token = RequestContext.begin(None)
    context.assign("team-a")
    yield context
    RequestContext.end(token)


async def test_without_a_gate_it_is_today_s_path(tenant):
    answering = Answering()
    pipeline, *_ = _pipeline(answering, quota=False)
    forwarded = await pipeline(CHAT)
    assert forwarded == Forwarded(answering.reply, "its place")
    assert answering.calls == [None]


async def test_an_admitted_request_carries_its_flow_and_is_charged(tenant):
    answering = Answering()
    pipeline, ledger, gate, registry = _pipeline(
        answering, TenantPolicy(weight=2.0, priority="high"))
    forwarded = await pipeline(CHAT)
    assert forwarded.usage is None and answering.calls == [Flow("team-a", 2.0, 0)]
    today = ledger.view("team-a")["today"]
    assert (today["requests"], today["prompt_tokens"], today["completion_tokens"]) == (1, 7, 3)
    assert gate.in_flight() == {"team-a": 0}
    assert ('omnia_infer_tenant_requests_total{tenant="team-a",decision="admitted"} 1'
            in registry.render())


async def test_a_stream_is_handed_its_tap_and_charged_when_it_closes(tenant):
    answering = Answering(Reply(content_type="text/event-stream"))
    pipeline, ledger, gate, _registry = _pipeline(answering)
    forwarded = await pipeline(CHAT)
    assert isinstance(forwarded.usage, UsageTap) and gate.in_flight() == {"team-a": 1}
    forwarded.usage.feed(b'data: {"x": 1}\n\ndata: [DONE]\n\n')
    forwarded.usage.close()
    assert gate.in_flight() == {"team-a": 0}
    assert ledger.view("team-a")["today"]["estimated_tokens"] == len(CHAT.body) // 4 + 1


async def test_audio_and_images_count_as_requests_only(tenant):
    answering = Answering(Reply(b"\x00" * 4000, "audio/mpeg"))
    pipeline, ledger, _gate, _registry = _pipeline(answering)
    await pipeline(SPEECH)
    today = ledger.view("team-a")["today"]
    assert today["requests"] == 1 and today["estimated_tokens"] == today["prompt_tokens"] == 0


async def test_over_a_limit_is_rate_limited_with_retry_after(tenant):
    pipeline, _ledger, _gate, registry = _pipeline(Answering(),
                                                 TenantPolicy(requests_per_minute=1))
    await pipeline(CHAT)
    with pytest.raises(RateLimited) as refused:
        await pipeline(CHAT)
    assert refused.value.status == 429 and refused.value.retry_after == 60
    assert refused.value.extra == {"tenant": "team-a", "limit": "requests_per_minute"}
    assert 'decision="rate_limited"} 1' in registry.render()


async def test_a_model_the_tenant_may_not_use_is_forbidden_and_costs_nothing(tenant):
    answering = Answering()
    pipeline, ledger, _gate, registry = _pipeline(
        answering, TenantPolicy(requests_per_minute=5, models=("llama*",)))
    with pytest.raises(Forbidden) as refused:
        await pipeline(CHAT)
    assert refused.value.extra == {"model": "qwen3"} and answering.calls == []
    assert ledger.view("team-a")["requests_left"] == 5
    assert 'decision="model"} 1' in registry.render()


async def test_a_refusal_from_serving_gives_the_request_back(tenant):
    pipeline, ledger, gate, _registry = _pipeline(Answering(raises=QueueFull("full")),
                                                TenantPolicy(requests_per_minute=2))
    with pytest.raises(QueueFullFailure) as refused:
        await pipeline(CHAT)
    assert refused.value.status == 503
    view = ledger.view("team-a")
    assert view["requests_left"] == 2 and view["today"]["refunded"] == 1
    assert gate.in_flight() == {"team-a": 0}


async def test_a_displaced_request_is_429_fair_share_and_given_back(tenant):
    pipeline, ledger, _gate, registry = _pipeline(Answering(raises=Displaced("taken")))
    with pytest.raises(DisplacedFailure) as refused:
        await pipeline(CHAT)
    assert refused.value.status == 429 and refused.value.extra == {"reason": "fair_share"}
    assert ledger.view("team-a")["today"]["refunded"] == 1
    assert 'decision="displaced"} 1' in registry.render()


async def test_anything_else_ends_the_admission(tenant):
    pipeline, ledger, gate, _registry = _pipeline(Answering(raises=RuntimeError("a bug")))
    with pytest.raises(RuntimeError):
        await pipeline(CHAT)
    assert gate.in_flight() == {"team-a": 0}
    assert ledger.view("team-a")["today"]["refunded"] == 0
