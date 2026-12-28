"""``Account`` after a precise route (0.17, D25): the router's predicted cached tokens
are counted with the engine's reported ones, for a JSON reply at once and for a stream by its
tap (beside tenancy's own charge); with no prediction, or a reply that reports none, nothing is
counted and the path is the one before."""

from __future__ import annotations

import json

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.metrics import ServingMetrics
from omnia_infer.coordinator.quota.ledger import QuotaLedger
from omnia_infer.core.home.tables.tenants import TenancySettings, TenantPolicy
from omnia_infer.core.telemetry import MetricRegistry, RequestContext
from omnia_infer.gateway.pipeline.exchange import Forwarded, UpstreamCall
from omnia_infer.gateway.quota.gate import QuotaGate
from tests.fakes.asking import way_to
from tests.gateway.pipeline.stages.test_quota import Reply
from tests.gateway.pipeline.test_pipeline import OneModel

REF = ModelRef("qwen3", Mode.GPU)
CHAT = UpstreamCall("text", "POST", "/v1/chat/completions", b'{"model": "qwen3"}',
                    counts_tokens=True)
USAGE = {"prompt_tokens": 64, "completion_tokens": 3,
         "prompt_tokens_details": {"cached_tokens": 48}}


class Predicting:
    """The last step, a precise route's prediction noted on the request as the admission does."""

    def __init__(self, reply, predicted=(32, 64)):
        self.reply = reply
        self.predicted = predicted
        self.meters = ServingMetrics(MetricRegistry())

    async def __call__(self, exchange, onward=None):
        if self.predicted is not None:
            exchange.context.note_prefix(*self.predicted)
        return Forwarded(self.reply, "its place")


def _pipeline(answering, quota=None):
    return way_to(answering, OneModel(REF), meters=answering.meters, quota=quota)


async def _call(pipeline):
    _context, token = RequestContext.begin(None)
    try:
        return await pipeline(CHAT)
    finally:
        RequestContext.end(token)


def _counted(answering) -> str:
    return answering.meters.registry.render()


async def test_a_json_reply_is_paired_at_once():
    answering = Predicting(Reply(json.dumps({"usage": USAGE}).encode()))
    forwarded = await _call(_pipeline(answering))
    text = _counted(answering)
    assert forwarded.usage is None
    assert 'omnia_infer_router_cached_tokens_total{model="qwen3",source="predicted"} 32.0' in text
    assert 'omnia_infer_router_cached_tokens_total{model="qwen3",source="reported"} 48.0' in text
    assert 'omnia_infer_router_prompt_tokens_total{model="qwen3"} 64.0' in text


async def test_a_stream_is_paired_by_its_tap_when_it_ends():
    stream = (b"data: " + json.dumps({"choices": [], "usage": USAGE}).encode()
              + b"\n\ndata: [DONE]\n\n")
    answering = Predicting(Reply(content_type="text/event-stream"))
    forwarded = await _call(_pipeline(answering))
    assert "cached_tokens" not in _counted(answering)
    forwarded.usage.feed(stream)
    forwarded.usage.close()
    assert 'source="reported"} 48.0' in _counted(answering)


async def test_without_a_prediction_or_a_report_nothing_is_counted():
    answering = Predicting(Reply(json.dumps({"usage": USAGE}).encode()), predicted=None)
    assert (await _call(_pipeline(answering))).usage is None
    unreported = Predicting(Reply(json.dumps({"usage": {"prompt_tokens": 9}}).encode()))
    await _call(_pipeline(unreported))
    streamed = Predicting(Reply(content_type="text/event-stream"), predicted=None)
    assert (await _call(_pipeline(streamed))).usage is None
    for f in (answering, unreported):
        assert "cached_tokens" not in _counted(f)


async def test_under_tenancy_the_tap_charges_and_pairs():
    gate = QuotaGate(QuotaLedger(TenancySettings(TenantPolicy(requests_per_minute=100))))
    answering = Predicting(Reply(content_type="text/event-stream"))
    forwarded = await _call(_pipeline(answering, quota=gate))
    forwarded.usage.feed(b"data: " + json.dumps({"choices": [], "usage": USAGE}).encode()
                         + b"\n\n")
    forwarded.usage.close()
    assert 'source="predicted"} 32.0' in _counted(answering)
    assert not any(gate.in_flight().values())  # the admission ended too
