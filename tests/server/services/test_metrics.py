"""``GatewayMetrics``: one request answered, streamed or not; a refusal by its code; the
build's version; a speed calibration by its outcome (1.1)."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.server.services.metrics import GatewayMetrics
from tests.helpers import use_kv


def _metrics():
    registry = MetricRegistry()
    return GatewayMetrics(registry, "9.9.9"), registry


def test_the_build_info_says_the_version():
    _metrics_, registry = _metrics()
    assert 'omnia_infer_build_info{version="9.9.9"} 1.0' in registry.render()


def test_the_kv_implementation_is_said(monkeypatch):
    _metrics_, registry = _metrics()
    monkeypatch.setenv("OMNIA_INFER_KV_KEYS", "python")
    assert 'omnia_infer_kv_implementation_info{implementation="python"} 1.0' \
        in registry.render()
    use_kv("rust", monkeypatch)
    assert 'omnia_infer_kv_implementation_info{implementation="rust"} 1.0' \
        in registry.render()


def test_a_plain_reply_is_counted_and_timed_with_no_stream():
    metrics, registry = _metrics()
    metrics.finished(route="/v1/models", method="GET", status=200, model="", mode="",
                     seconds=0.02, first_chunk=None, stream_seconds=None, outcome="completed")
    text = registry.render()
    assert ('omnia_infer_requests_total{route="/v1/models",method="GET",status="200",model="",'
            'mode=""} 1.0') in text
    assert 'omnia_infer_request_seconds_count{route="/v1/models",model="",mode=""} 1.0' in text
    assert "omnia_infer_first_chunk_seconds_count" not in text
    assert "omnia_infer_stream_seconds_count" not in text


def test_a_streamed_reply_records_its_first_chunk_and_its_stream():
    metrics, registry = _metrics()
    metrics.finished(route="/v1/chat/completions", method="POST", status=200, model="qwen",
                     mode="gpu", seconds=0.1, first_chunk=0.2, stream_seconds=3.0,
                     outcome="disconnected")
    text = registry.render()
    assert 'omnia_infer_first_chunk_seconds_count{model="qwen",mode="gpu"} 1.0' in text
    assert ('omnia_infer_stream_seconds_count{model="qwen",mode="gpu",outcome="disconnected"} '
            '1.0') in text


def test_a_refusal_is_counted_by_its_code():
    metrics, registry = _metrics()
    metrics.refused(ModelRef("qwen", Mode.CPU), "queue_full")
    metrics.refused(ModelRef("qwen", Mode.CPU), "queue_full")
    assert ('omnia_infer_refusals_total{model="qwen",mode="cpu",code="queue_full"} 2.0'
            in registry.render())


def test_a_calibration_is_counted_by_engine_mode_and_outcome():
    metrics, registry = _metrics()
    metrics.calibrated("llamacpp", "gpu", "measured")
    metrics.calibrated("llamacpp", "gpu", "measured")
    metrics.calibrated("llamacpp", "cpu", "skipped")
    text = registry.render()
    assert ('omnia_infer_calibrations_total{engine="llamacpp",mode="gpu",outcome="measured"} '
            '2.0') in text
    assert 'omnia_infer_calibrations_total{engine="llamacpp",mode="cpu",outcome="skipped"} 1.0' \
        in text


def test_a_worker_says_its_implementation_and_counts_no_unread_prompt():
    from omnia_infer.server.services.metrics import GatewayProcessMetrics

    registry = MetricRegistry()
    GatewayProcessMetrics(registry, "gw-0", supervisor=False, version="9.9.9")
    text = registry.render()
    assert 'omnia_infer_gateway_worker_info{implementation="python",version="9.9.9"} 1' in text
    assert "omnia_infer_gateway_unread_prompts_total 0" in text
    supervisor = MetricRegistry()
    GatewayProcessMetrics(supervisor, "supervisor", supervisor=True)
    assert "omnia_infer_gateway_worker_info" not in supervisor.render()
