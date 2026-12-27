"""``EngineGauges``: where an engine publishes one replica's load, and that load read in one
shape (D12), never raising: what an engine does not say is unknown, never zero."""

from __future__ import annotations

import json

import pytest

from omnia_infer.core.contracts.engine.gauges import EngineGauges, EngineLoad
from omnia_infer.engines.base import Engine
from omnia_infer.engines.text.backends.llamacpp.engine import LlamaCppEngine
from omnia_infer.engines.text.backends.vllm.engine import VllmEngine

#: A vLLM V1 ``/metrics`` excerpt, as one replica serves it.
VLLM_V1 = b"""\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="qwen"} 3.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="qwen"} 2.0
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="qwen"} 0.4125
vllm:prompt_tokens_total{engine="0",model_name="qwen"} 12345.0
"""
#: vLLM V0's names: the KV gauge was ``gpu_cache_usage_perc``.
VLLM_V0 = b"""\
vllm:num_requests_running{model_name="qwen"} 1.0
vllm:num_requests_waiting{model_name="qwen"} 0.0
vllm:gpu_cache_usage_perc{model_name="qwen"} 0.05
"""


def test_vllm_v1_names_are_read():
    assert VllmEngine.gauges.read(VLLM_V1) == EngineLoad(3, 2, 0.4125)


def test_vllm_v0_kv_name_is_the_fallback():
    assert VllmEngine.gauges.read(VLLM_V0) == EngineLoad(1, 0, 0.05)


def test_several_series_are_summed_and_kv_takes_the_largest():
    body = (b'vllm:num_requests_running{engine="0"} 2\n'
            b'vllm:num_requests_running{engine="1"} 3\n'
            b'vllm:num_requests_waiting{engine="0"} 1\n'
            b'vllm:num_requests_waiting{engine="1"} 4\n'
            b'vllm:kv_cache_usage_perc{engine="0"} 0.2\n'
            b'vllm:kv_cache_usage_perc{engine="1"} 0.7\n')
    assert VllmEngine.gauges.read(body) == EngineLoad(5, 5, 0.7)


def test_labels_with_spaces_and_braces_and_a_timestamp_are_read():
    body = (b'vllm:num_requests_running{model_name="my model {v2}",note="a \\"q\\""} 4 '
            b'1700000000000\n'
            b'vllm:num_requests_waiting 1\n')
    assert VllmEngine.gauges.read(body) == EngineLoad(4, 1, None)


def test_the_first_name_present_wins_over_a_later_one():
    gauges = EngineGauges.prometheus(running=("new", "old"), waiting=(), kv_usage=("k1", "k2"))
    assert gauges.read(b"old 9\nnew 1\nk2 0.9\n") == EngineLoad(1, None, 0.9)


def test_missing_names_and_non_finite_values_are_unknown():
    body = b"vllm:num_requests_running NaN\nsomething_else 3\nnot a sample line\n"
    assert VllmEngine.gauges.read(body) == EngineLoad()


def test_llamacpp_slots_count_the_ones_processing():
    slots = [{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False},
             {"id": 2, "is_processing": True}, "odd"]
    assert LlamaCppEngine.gauges.read(json.dumps(slots).encode()) == EngineLoad(2, None, None)


@pytest.mark.parametrize("body", [b"<html>not json</html>", b'{"slots": 2}', b"\xff\xfe",
                                  b""])
def test_an_unreadable_slots_body_is_unknown(body):
    assert LlamaCppEngine.gauges.read(body) == EngineLoad()


@pytest.mark.parametrize("gauges", [EngineGauges(), EngineGauges(path="/m", format="carrier"),
                                    EngineGauges(format="prometheus")])
def test_no_path_or_an_unknown_format_reads_nothing(gauges):
    assert gauges.read(VLLM_V1) == EngineLoad()


def test_an_engine_publishes_nothing_unless_it_declares_gauges():
    assert Engine.gauges == EngineGauges() and not Engine.gauges.path


def test_vllm_declares_prometheus_and_llamacpp_its_slots():
    assert (VllmEngine.gauges.format, VllmEngine.gauges.path) == ("prometheus", "/metrics")
    assert (LlamaCppEngine.gauges.format, LlamaCppEngine.gauges.path) == ("slots", "/slots")
