"""``scripts/bench_mac_engines.py`` (D42): the engines take turns in a rotated order, each round
is measured through ``omnia-infer bench``'s own runner, and the table carries the per-stream and
total rates, TTFT, memory, the roofline efficiency, the ratio to the first engine, and D42's
decision rules. A dry run against two fake engines renders it (its rows in the engines' order:
which one is faster depends on the host, so the one-stream order is checked on fixed figures)."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.fakes.engine_server import FakeEngineServer

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("bench_mac_engines",
                                               ROOT / "scripts/bench_mac_engines.py")
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench  # its dataclasses look their module up there
_SPEC.loader.exec_module(bench)


class _Recorded(bench.UrlTarget):
    """A fake engine that says when its round starts and stops."""

    def __init__(self, engine, url, log):
        super().__init__(engine, url)
        self._log = log

    def start(self):
        self._log.append(("start", self.engine))

    def stop(self):
        self._log.append(("stop", self.engine))


def _m(engine, concurrency, run, stream, total, ttft=(100.0,), peak=1000.0):
    return bench.Measurement(engine, concurrency, run, stream, total, tuple(ttft), peak, 4, 0)


def test_a_dry_run_against_two_fake_engines_renders_a_table():
    log = []
    with FakeEngineServer(model="m", tokens=6, delay=0.001) as fast, \
            FakeEngineServer(model="m", tokens=6, delay=0.004) as slow:
        targets = [_Recorded("fast", fast.url, log), _Recorded("slow", slow.url, log)]
        matrix = bench.MacEngineBench(targets, model="m", concurrency=(1, 2), runs=2,
                                      max_tokens=6, requests=lambda c: 2 * c,
                                      log=lambda line: None)
        measurements = matrix.run()

    assert log == [("start", "fast"), ("stop", "fast"), ("start", "slow"), ("stop", "slow"),
                   ("start", "slow"), ("stop", "slow"), ("start", "fast"), ("stop", "fast")]
    assert len(measurements) == 8 and all(m.failed == 0 for m in measurements)
    assert {engine: len(seconds) for engine, seconds in matrix.load_s.items()} == {
        "fast": 2, "slow": 2}
    table = bench.ResultTable(measurements, {"fast": 1000.0})
    lines = table.markdown().splitlines()
    assert lines[0].startswith("| Engine | Streams | Decode tok/s per stream | Total tok/s")
    assert len(lines) == 2 + 4
    assert lines[2].startswith("| fast | 1 |") and lines[3].startswith("| slow | 1 |")
    assert lines[2].endswith("| 1.00x |")
    assert lines[3].split("|")[8].strip() == "n/a"  # no roofline for it
    bench_load = bench.ResultTable(measurements, load_s={"fast": [0.1, 0.3, 0.2]}).markdown()
    assert bench_load.splitlines()[-1] == "Start to first answer, s: fast 0.2 (0.1-0.3)"


def test_measurements_round_trip_through_their_json():
    measurement = _m("mlx", 1, 0, 40.0, 39.0, ttft=(90.0, 110.0))
    data = json.loads(json.dumps([dataclasses.asdict(measurement)]))
    again = bench.Measurement(**{**data[0], "ttft_ms": tuple(data[0]["ttft_ms"])})
    assert again == measurement


def test_each_row_takes_medians_and_pools_ttft_over_runs():
    rows = bench.ResultTable([_m("a", 1, r, s, s, ttft=(t,), peak=p) for r, (s, t, p) in
                              enumerate([(30.0, 100.0, 900.0), (40.0, 300.0, 1100.0),
                                         (35.0, 200.0, 1000.0)])]).rows
    row = rows[("a", 1)]
    assert (row.stream_tps, row.total_tps, row.ttft_p50, row.peak_mib) == (35.0, 35.0, 200.0,
                                                                          1100.0)
    assert "35.0 (30.0-40.0)" in bench.ResultTable(
        [_m("a", 1, r, s, s) for r, s in enumerate([30.0, 40.0, 35.0])]).markdown()


def test_the_one_stream_winner_heads_the_order():
    table = bench.ResultTable([_m("llamacpp", 1, 0, 35.0, 35.0), _m("mlx", 1, 0, 41.0, 40.0),
                               _m("vllm_metal", 1, 0, 38.0, 37.0)])
    assert table.single_stream_order() == ["mlx", "vllm_metal", "llamacpp"]
    assert "One-stream order (the catalog's): mlx, vllm_metal, llamacpp." in table.verdict()


def test_the_multi_user_rule_needs_more_total_and_a_bounded_ttft_p99():
    def table(total, ttft):
        return bench.ResultTable([_m("llamacpp", 8, 0, 20.0, 100.0, ttft=(1000.0,)),
                                  _m("vllm_metal", 8, 0, 20.0, total, ttft=(ttft,))])

    assert table(130.0, 1500.0).multi_user() is True
    assert table(129.0, 1000.0).multi_user() is False  # not 1.3x the total
    assert table(200.0, 1600.0).multi_user() is False  # TTFT p99 beyond 1.5x
    assert bench.ResultTable([_m("llamacpp", 8, 0, 20.0, 100.0)]).multi_user() is None
    assert "not met" in table(129.0, 1000.0).verdict()


@pytest.mark.skipif(sys.platform == "win32", reason="ps: the script is the Mac's")
def test_the_sampler_finds_a_process_s_children():
    parent = subprocess.Popen([sys.executable, "-c",
                               "import subprocess, sys, time; "
                               "c = subprocess.Popen([sys.executable, '-c', "
                               "'import time; time.sleep(30)']); time.sleep(30)"])
    try:
        for _ in range(100):
            children = bench.MemorySampler.descendants(parent.pid)
            if children:
                break
            time.sleep(0.05)
        assert len(children) == 1
        assert bench.MemorySampler(parent.pid).sample() > 0
    finally:
        for pid in bench.MemorySampler.descendants(parent.pid):
            subprocess.run(["kill", str(pid)], check=False)
        parent.kill()
        parent.wait()
