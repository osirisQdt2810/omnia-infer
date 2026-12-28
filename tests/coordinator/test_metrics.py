"""``ServingMetrics`` and ``RefMeter``: a ref's waits and loads under its model and mode; a
detached meter records with no registry anyone reads; the gateway's own load at each scrape."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.metrics import CalibrationMetrics, RefMeter, ServingMetrics
from omnia_infer.coordinator.model_manager import Occupancy
from omnia_infer.core.telemetry import MetricRegistry
from tests.fakes.managers import local_manager

GPU = ModelRef("qwen", Mode.GPU)


def counts(histogram) -> dict[tuple, float]:
    """A histogram's ``_count`` per label set."""
    return {labels: value for name, labels, value in histogram.series()
            if name.endswith("_count")}


def test_a_refs_meter_records_under_its_model_and_mode():
    metrics = ServingMetrics(MetricRegistry())
    meter = metrics.for_ref(GPU)
    meter.waited("slot", 0.01)
    meter.loaded("ok", 12.0)
    meter.loaded("failed", 3.0)
    assert counts(metrics.queue_wait) == {
        (("model", "qwen"), ("mode", "gpu"), ("stage", "slot")): 1}
    assert metrics.loads.samples() == [
        ({"model": "qwen", "mode": "gpu", "outcome": "failed"}, 1.0),
        ({"model": "qwen", "mode": "gpu", "outcome": "ok"}, 1.0)]
    assert counts(metrics.load_seconds) == {(("model", "qwen"), ("mode", "gpu")): 1}


def test_a_detached_meter_records_into_a_registry_of_its_own():
    meter = RefMeter.detached("qwen")
    meter.waited("door", 1.0)
    meter.loaded("cancelled", 1.0)
    assert (meter.model, meter.mode) == ("qwen", "")


def test_placed_counts_the_step_and_times_the_wait():
    metrics = ServingMetrics(MetricRegistry())
    metrics.placed("nvidia", "new_gpu", 0.2)
    assert metrics.placements.samples() == [({"probe": "nvidia", "step": "new_gpu"}, 1.0)]
    assert counts(metrics.placement_wait) == {(("probe", "nvidia"),): 1}


def test_track_renders_the_load_read_at_each_scrape():
    registry = MetricRegistry()
    rows = [Occupancy(GPU, in_flight=2, waiting=3, running=1, starting=0)]
    ServingMetrics(registry).track(lambda: rows)
    text = registry.render()
    assert 'omnia_infer_requests_in_flight{model="qwen",mode="gpu"} 2.0' in text
    assert 'omnia_infer_requests_waiting{model="qwen",mode="gpu"} 3.0' in text
    assert 'omnia_infer_replicas{model="qwen",mode="gpu",state="running"} 1.0' in text
    assert 'omnia_infer_replicas{model="qwen",mode="gpu",state="starting"} 0.0' in text
    rows[0] = Occupancy(GPU, 0, 0, 0, 0)
    assert 'omnia_infer_requests_in_flight{model="qwen",mode="gpu"} 0.0' in registry.render()


def test_two_sources_tracked_on_one_metrics_add_up():
    """A second ``ModelManager`` on the same ``ServingMetrics`` adds its load to the same gauges
    instead of failing on a duplicate metric."""

    registry = MetricRegistry()
    metrics = ServingMetrics(registry)
    local_manager({}, metrics=metrics)
    local_manager({}, metrics=metrics)
    metrics.track(lambda: [Occupancy(GPU, in_flight=1, waiting=0, running=1, starting=0)])
    metrics.track(lambda: [Occupancy(GPU, in_flight=2, waiting=0, running=1, starting=0)])
    text = registry.render()
    assert text.count("# TYPE omnia_infer_requests_in_flight gauge") == 1
    assert 'omnia_infer_requests_in_flight{model="qwen",mode="gpu"} 3.0' in text
    assert 'omnia_infer_replicas{model="qwen",mode="gpu",state="running"} 2.0' in text


def test_a_calibration_is_counted_by_engine_mode_and_outcome():
    registry = MetricRegistry()
    metrics = CalibrationMetrics(registry)
    metrics.calibrated("llamacpp", "gpu", "measured")
    metrics.calibrated("llamacpp", "gpu", "measured")
    metrics.calibrated("llamacpp", "cpu", "skipped")
    text = registry.render()
    assert ('omnia_infer_calibrations_total{engine="llamacpp",mode="gpu",outcome="measured"} '
            '2.0') in text
    assert 'omnia_infer_calibrations_total{engine="llamacpp",mode="cpu",outcome="skipped"} 1.0' \
        in text
