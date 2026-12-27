"""A saturated pool refused (``[routing] saturation = "enforce"``) reaches the client as 429
``queue_full`` with ``reason: "saturated"`` and ``Retry-After``, counted as ``queue_full``."""

from __future__ import annotations

import pytest

from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.inference.serving.routing.saturation import Saturated
from omnia_infer.server.services.failures import QueueFullFailure, SaturatedFailure
from omnia_infer.server.services.inference import UpstreamCall
from omnia_infer.server.services.metrics import GatewayMetrics
from tests.server.services.test_inference import (
    CHAT,
    GPU_QWEN,
    OneModel,
    Recording,
    _service,
)


async def test_saturated_is_a_429_queue_full_counted_as_queue_full():
    registry = MetricRegistry()
    with pytest.raises(SaturatedFailure) as refused:
        await _service(Recording(Saturated("every replica is busy")), OneModel(GPU_QWEN),
                       GatewayMetrics(registry, "test")).call(
            "text", UpstreamCall("POST", CHAT, b"{}"))
    failure = refused.value
    assert isinstance(failure, QueueFullFailure)
    assert (failure.status, failure.code, failure.retry_after) == (429, "queue_full", 5)
    assert failure.extra == {"reason": "saturated"}
    assert failure.message == "every replica is busy"
    assert ('omnia_infer_refusals_total{model="qwen",mode="gpu",code="queue_full"} 1.0'
            in registry.render())


def test_a_plain_full_queue_is_still_503():
    assert QueueFullFailure("full").status == 503
