"""The router's counters on ``ServingMetrics``: each rendered under the model, mode and its own
label; a prefix count of 0 adds no series."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.inference.serving.metrics import ServingMetrics


def test_the_three_counters_render_with_their_labels():
    registry = MetricRegistry()
    meter = ServingMetrics(registry).for_ref(ModelRef("qwen", Mode.GPU))
    meter.routed("prefix")
    meter.routed("prefix")
    meter.prefix_chunks(3, 1)
    meter.saturated("shadow")
    text = registry.render()
    assert 'omnia_infer_router_picks_total{model="qwen",mode="gpu",reason="prefix"} 2.0' in text
    assert ('omnia_infer_router_prefix_chunks_total{model="qwen",mode="gpu",outcome="matched"} '
            '3.0') in text
    assert ('omnia_infer_router_prefix_chunks_total{model="qwen",mode="gpu",outcome="missed"} '
            '1.0') in text
    assert ('omnia_infer_router_saturated_total{model="qwen",mode="gpu",action="shadow"} 1.0'
            in text)


def test_a_count_of_zero_adds_no_series():
    metrics = ServingMetrics(MetricRegistry())
    meter = metrics.for_ref(ModelRef("qwen", Mode.GPU))
    meter.prefix_chunks(0, 0)
    assert metrics.router_prefix.samples() == []
    meter.prefix_chunks(0, 2)
    assert metrics.router_prefix.samples() == [
        ({"model": "qwen", "mode": "gpu", "outcome": "missed"}, 2.0)]


def test_before_any_route_only_their_headers_show():
    registry = MetricRegistry()
    ServingMetrics(registry)
    text = registry.render()
    assert "# TYPE omnia_infer_router_picks_total counter" in text
    assert "omnia_infer_router_picks_total{" not in text
