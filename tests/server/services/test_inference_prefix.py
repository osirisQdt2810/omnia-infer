"""``InferenceService`` after a precise route (0.17, D25): the router's predicted cached tokens
are counted with the engine's reported ones, for a JSON reply at once and for a stream by its
tap (beside tenancy's own charge); with no prediction, or a reply that reports none, nothing is
counted and the path is the one before."""

from __future__ import annotations

import json
from types import SimpleNamespace

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.home.tenants import TenancySettings, TenantPolicy
from omnia_infer.core.telemetry import MetricRegistry, RequestContext
from omnia_infer.inference.serving.ledger import QuotaLedger
from omnia_infer.inference.serving.metrics import RefMeter
from omnia_infer.inference.serving.quota import QuotaGate
from omnia_infer.server.services.inference import InferenceService, ModelResolver, UpstreamCall
from omnia_infer.server.services.metrics import GatewayMetrics
from tests.server.services.test_inference import OneModel
from tests.server.services.test_inference_quota import Reply

REF = ModelRef("qwen3", Mode.GPU)
CHAT = UpstreamCall("POST", "/v1/chat/completions", b'{"model": "qwen3"}')
USAGE = {"prompt_tokens": 64, "completion_tokens": 3,
         "prompt_tokens_details": {"cached_tokens": 48}}


class Predicting:
    """The coordinator, noting a precise route's prediction on the request as the pool does."""

    def __init__(self, reply, predicted=(32, 64)):
        self.reply = reply
        self.predicted = predicted
        self.worker = SimpleNamespace(meter=RefMeter.detached("qwen3"))

    async def forward(self, ref, method, path, body, headers, **kwargs):
        if self.predicted is not None:
            RequestContext.current().note_prefix(*self.predicted)
        return self.reply, self.worker


def _service(forwarder, quota=None):
    return InferenceService(forwarder, ModelResolver(OneModel(REF)), OneModel(REF),
                            GatewayMetrics(MetricRegistry(), "test"), quota=quota)


async def _call(service, kind="text"):
    _context, token = RequestContext.begin(None)
    try:
        return await service.call(kind, CHAT)
    finally:
        RequestContext.end(token)


def _counted(forwarder) -> str:
    return forwarder.worker.meter._metrics.registry.render()


async def test_a_json_reply_is_paired_at_once():
    forwarder = Predicting(Reply(json.dumps({"usage": USAGE}).encode()))
    forwarded = await _call(_service(forwarder))
    text = _counted(forwarder)
    assert forwarded.usage is None
    assert 'omnia_infer_router_cached_tokens_total{model="qwen3",source="predicted"} 32.0' in text
    assert 'omnia_infer_router_cached_tokens_total{model="qwen3",source="reported"} 48.0' in text
    assert 'omnia_infer_router_prompt_tokens_total{model="qwen3"} 64.0' in text


async def test_a_stream_is_paired_by_its_tap_when_it_ends():
    stream = (b"data: " + json.dumps({"choices": [], "usage": USAGE}).encode()
              + b"\n\ndata: [DONE]\n\n")
    forwarder = Predicting(Reply(content_type="text/event-stream"))
    forwarded = await _call(_service(forwarder))
    assert "cached_tokens" not in _counted(forwarder)
    forwarded.usage.feed(stream)
    forwarded.usage.close()
    assert 'source="reported"} 48.0' in _counted(forwarder)


async def test_without_a_prediction_or_a_report_nothing_is_counted():
    forwarder = Predicting(Reply(json.dumps({"usage": USAGE}).encode()), predicted=None)
    assert (await _call(_service(forwarder))).usage is None
    unreported = Predicting(Reply(json.dumps({"usage": {"prompt_tokens": 9}}).encode()))
    await _call(_service(unreported))
    streamed = Predicting(Reply(content_type="text/event-stream"), predicted=None)
    assert (await _call(_service(streamed))).usage is None
    for f in (forwarder, unreported):
        assert "cached_tokens" not in _counted(f)


async def test_under_tenancy_the_tap_charges_and_pairs():
    gate = QuotaGate(QuotaLedger(TenancySettings(TenantPolicy(requests_per_minute=100))))
    forwarder = Predicting(Reply(content_type="text/event-stream"))
    forwarded = await _call(_service(forwarder, quota=gate))
    forwarded.usage.feed(b"data: " + json.dumps({"choices": [], "usage": USAGE}).encode()
                         + b"\n\n")
    forwarded.usage.close()
    assert 'source="predicted"} 32.0' in _counted(forwarder)
    assert not any(gate.in_flight().values())  # the admission ended too
