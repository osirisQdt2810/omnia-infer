"""``BenchPlan``: what cannot be run is refused before anything is sent; the body asks for a
streamed, greedy reply with its usage; ``describe()`` never holds a key."""

from __future__ import annotations

import json

import pytest

from omnia_infer.bootstrap.commands.tools.bench.load.timing import RequestTiming
from omnia_infer.bootstrap.commands.tools.bench.plan import BenchPlan, Slo

URL = "http://127.0.0.1:8721"


@pytest.mark.parametrize("change, said", [
    ({"url": "ftp://x"}, "http"), ({"model": ""}, "model"), ({"mode": "tpu"}, "mode"),
    ({"concurrency": 0}, "concurrency"), ({"duration_s": 5.0}, "not both"),
    ({"requests": None}, "not both"), ({"requests": 0}, "requests"),
    ({"requests": None, "duration_s": 0.0}, "duration"), ({"warmup": -1}, "warmup"),
    ({"prompt": ""}, "prompt"), ({"max_tokens": 0}, "max tokens"), ({"timeout_s": 0}, "timeout"),
    ({"slo": Slo(ttft_ms=0)}, "SLO"),
])
def test_what_cannot_be_run_is_a_value_error(change, said):
    with pytest.raises(ValueError, match=said):
        BenchPlan(**{"url": URL, "model": "qwen", **change})


def test_a_duration_alone_is_a_plan():
    assert BenchPlan(URL, "qwen", requests=None, duration_s=2.5).duration_s == 2.5


def test_the_body_streams_greedily_with_its_usage():
    body = json.loads(BenchPlan(URL, "qwen", max_tokens=16, prompt="hi").body())
    assert body == {"model": "qwen", "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16, "stream": True, "stream_options": {"include_usage": True},
                    "temperature": 0}
    assert json.loads(BenchPlan(URL, "qwen", ignore_eos=True).body())["ignore_eos"] is True


def test_describe_says_the_plan_and_never_a_key():
    described = BenchPlan(URL, "qwen", slo=Slo(ttft_ms=2000)).describe()
    assert described["model"] == "qwen" and described["slo"] == {"ttft_ms": 2000,
                                                                 "tpot_ms": None}
    assert not {"api_key", "key", "token", "authorization"} & set(described)


def _timing(ok=True, ttft=0.5, tokens=11, e2e=1.5):
    return RequestTiming("r", "", ok, 200, "", 0.0, None if ttft is None else ttft, e2e,
                         tokens, ())


class TestSlo:
    def test_without_bounds_it_is_not_given(self):
        assert not Slo().given() and Slo(tpot_ms=50).given()

    def test_met_within_every_bound(self):
        # TTFT 500 ms; TPOT (1.5 - 0.5) / 10 = 100 ms
        assert Slo(ttft_ms=500, tpot_ms=100).met(_timing())
        assert not Slo(ttft_ms=499).met(_timing())
        assert not Slo(tpot_ms=99).met(_timing())

    def test_a_failed_request_never_meets_it(self):
        assert not Slo(ttft_ms=10_000).met(_timing(ok=False))

    def test_one_token_has_no_tpot_to_miss_and_none_misses_ttft(self):
        assert Slo(tpot_ms=1).met(_timing(tokens=1))
        assert not Slo(ttft_ms=10_000).met(_timing(ttft=None, tokens=0))
