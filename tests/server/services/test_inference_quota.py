"""``InferenceService`` under tenancy: a request is admitted through the quota gate for its
token's tenant, forwarded with its flow, and charged once it is over (a JSON reply at once, a
stream by its tap); a refusal from serving gives the request back; over a limit is 429
``rate_limited``, a model the tenant may not use 403, a displaced request 429 ``queue_full``
``fair_share``. Without a gate (``quota=None``) every request goes straight on."""

from __future__ import annotations

import json

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.errors import Forbidden
from omnia_infer.core.home.tenants import TenancySettings, TenantPolicy
from omnia_infer.core.telemetry import MetricRegistry, RequestContext
from omnia_infer.inference.serving.ledger import QuotaLedger
from omnia_infer.inference.serving.quota.gate import QuotaGate
from omnia_infer.inference.serving.quota.usage import UsageTap
from omnia_infer.inference.serving.replicas.fairness import Flow
from omnia_infer.inference.serving.replicas.request_queue import Displaced, QueueFull
from omnia_infer.server.services.failures import (
    DisplacedFailure,
    QueueFullFailure,
    RateLimited,
)
from omnia_infer.server.services.inference import (
    Forwarded,
    InferenceService,
    ModelResolver,
    UpstreamCall,
)
from omnia_infer.server.services.metrics import GatewayMetrics
from omnia_infer.server.services.tenancy.metrics import TenantMetrics
from tests.server.services.test_inference import OneModel

REF = ModelRef("qwen3", Mode.GPU)
CHAT = UpstreamCall("POST", "/v1/chat/completions", b'{"model": "qwen3"}' + b" " * 400)


class Reply:
    def __init__(self, body=b"", content_type="application/json"):
        self.content = body
        self.headers = {"content-type": content_type}


class Forwarder:
    """What the coordinator does with a request: answers, or refuses with ``raises``."""

    def __init__(self, reply=None, raises=None):
        self.reply = reply or Reply(json.dumps({"usage": {"prompt_tokens": 7,
                                                          "completion_tokens": 3}}).encode())
        self.raises = raises
        self.calls = []

    async def forward(self, ref, method, path, body, headers, **kwargs):
        self.calls.append(kwargs)
        if self.raises is not None:
            raise self.raises
        return self.reply, "worker"


def _service(forwarder, policy=None, quota=True):
    registry = MetricRegistry()
    policy = policy or TenantPolicy()
    ledger = QuotaLedger(TenancySettings(TenantPolicy(), {"team-a": policy}))
    gate = QuotaGate(ledger) if quota else None
    tenants = TenantMetrics(registry, gate) if gate is not None else None
    service = InferenceService(forwarder, ModelResolver(OneModel(REF)),
                               GatewayMetrics(registry, "t"), quota=gate,
                               tenant_metrics=tenants)
    return service, ledger, gate, registry


@pytest.fixture
def tenant():
    context, token = RequestContext.begin(None)
    context.assign("team-a")
    yield context
    RequestContext.end(token)


async def test_without_a_gate_it_is_today_s_path(tenant):
    forwarder = Forwarder()
    service, *_ = _service(forwarder, quota=False)
    forwarded = await service.call("text", CHAT)
    assert forwarded == Forwarded(forwarder.reply, "worker")
    assert forwarder.calls == [{}]


async def test_an_admitted_request_carries_its_flow_and_is_charged(tenant):
    forwarder = Forwarder()
    service, ledger, gate, registry = _service(
        forwarder, TenantPolicy(weight=2.0, priority="high"))
    forwarded = await service.call("text", CHAT)
    assert forwarded.usage is None and forwarder.calls == [{"flow": Flow("team-a", 2.0, 0)}]
    today = ledger.view("team-a")["today"]
    assert (today["requests"], today["prompt_tokens"], today["completion_tokens"]) == (1, 7, 3)
    assert gate.in_flight() == {"team-a": 0}
    assert ('omnia_infer_tenant_requests_total{tenant="team-a",decision="admitted"} 1'
            in registry.render())


async def test_a_stream_is_handed_its_tap_and_charged_when_it_closes(tenant):
    forwarder = Forwarder(Reply(content_type="text/event-stream"))
    service, ledger, gate, _registry = _service(forwarder)
    forwarded = await service.call("text", CHAT)
    assert isinstance(forwarded.usage, UsageTap) and gate.in_flight() == {"team-a": 1}
    forwarded.usage.feed(b'data: {"x": 1}\n\ndata: [DONE]\n\n')
    forwarded.usage.close()
    assert gate.in_flight() == {"team-a": 0}
    assert ledger.view("team-a")["today"]["estimated_tokens"] == len(CHAT.body) // 4 + 1


async def test_audio_and_images_count_as_requests_only(tenant):
    forwarder = Forwarder(Reply(b"\x00" * 4000, "audio/mpeg"))
    service, ledger, _gate, _registry = _service(forwarder)
    await service.call("tts", CHAT)
    today = ledger.view("team-a")["today"]
    assert today["requests"] == 1 and today["estimated_tokens"] == today["prompt_tokens"] == 0


async def test_over_a_limit_is_rate_limited_with_retry_after(tenant):
    service, _ledger, _gate, registry = _service(Forwarder(),
                                                 TenantPolicy(requests_per_minute=1))
    await service.call("text", CHAT)
    with pytest.raises(RateLimited) as refused:
        await service.call("text", CHAT)
    assert refused.value.status == 429 and refused.value.retry_after == 60
    assert refused.value.extra == {"tenant": "team-a", "limit": "requests_per_minute"}
    assert 'decision="rate_limited"} 1' in registry.render()


async def test_a_model_the_tenant_may_not_use_is_forbidden_and_costs_nothing(tenant):
    forwarder = Forwarder()
    service, ledger, _gate, registry = _service(
        forwarder, TenantPolicy(requests_per_minute=5, models=("llama*",)))
    with pytest.raises(Forbidden) as refused:
        await service.call("text", CHAT)
    assert refused.value.extra == {"model": "qwen3"} and forwarder.calls == []
    assert ledger.view("team-a")["requests_left"] == 5
    assert 'decision="model"} 1' in registry.render()


async def test_a_refusal_from_serving_gives_the_request_back(tenant):
    service, ledger, gate, _registry = _service(Forwarder(raises=QueueFull("full")),
                                                TenantPolicy(requests_per_minute=2))
    with pytest.raises(QueueFullFailure) as refused:
        await service.call("text", CHAT)
    assert refused.value.status == 503
    view = ledger.view("team-a")
    assert view["requests_left"] == 2 and view["today"]["refunded"] == 1
    assert gate.in_flight() == {"team-a": 0}


async def test_a_displaced_request_is_429_fair_share_and_given_back(tenant):
    service, ledger, _gate, registry = _service(Forwarder(raises=Displaced("taken")))
    with pytest.raises(DisplacedFailure) as refused:
        await service.call("text", CHAT)
    assert refused.value.status == 429 and refused.value.extra == {"reason": "fair_share"}
    assert ledger.view("team-a")["today"]["refunded"] == 1
    assert 'decision="displaced"} 1' in registry.render()


async def test_anything_else_ends_the_admission(tenant):
    service, ledger, gate, _registry = _service(Forwarder(raises=RuntimeError("a bug")))
    with pytest.raises(RuntimeError):
        await service.call("text", CHAT)
    assert gate.in_flight() == {"team-a": 0}
    assert ledger.view("team-a")["today"]["refunded"] == 0
