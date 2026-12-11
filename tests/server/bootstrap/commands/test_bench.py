"""``omnia-infer bench`` end to end against a fake streaming engine, on the real clock: the
counts and tokens of a run, the same twice; usage mistakes exit 2; nothing succeeding is
``bench_failed``; the key comes from the environment and is never printed."""

from __future__ import annotations

import json

import pytest

from omnia_infer import cli
from tests.helpers import free_port
from tests.inference.bench.fake_engine import FakeStreamingEngine

KEY = "sk-very-secret-bench-key"


def _bench(capsys, url, *extra) -> tuple[int, list[dict], str]:
    code = cli.main(["bench", "--url", url, "--model", "qwen", *extra])
    captured = capsys.readouterr()
    return code, [json.loads(line) for line in captured.out.splitlines()], captured.err


def _summary(lines) -> dict:
    return next(line for line in lines if line["event"] == "summary")


def test_a_run_counts_every_request_and_token(capsys):
    with FakeStreamingEngine(delay=0.001) as engine:
        args = ("--requests", "8", "--concurrency", "4", "--max-tokens", "16",
                "--slo-ttft-ms", "5000", "--slo-tpot-ms", "1000")
        code, lines, err = _bench(capsys, engine.url, *args)
        again = _summary(_bench(capsys, engine.url, *args)[1])
    assert code == 0
    assert lines[0]["event"] == "bench_start" and lines[0]["concurrency"] == 4
    summary = _summary(lines)
    assert summary["requests"] == {"completed": 8, "failed": 0, "errors": {}}
    assert summary["output_tokens"] == 128 and summary["goodput"]["slo_met"] == 8
    assert summary["ttft_ms"]["p50"] > 0 and summary["throughput"]["output_tokens_per_s"] > 0
    assert (again["requests"], again["output_tokens"]) == (summary["requests"], 128)
    assert "TTFT ms" in err
    ids = [headers["x-request-id"] for headers in engine.received]
    assert len(ids) == 2 * (8 + 1) and all(i.startswith("bench-") for i in ids)


def test_per_request_lines_and_the_mode_header(capsys):
    with FakeStreamingEngine() as engine:
        code, lines, _err = _bench(capsys, engine.url, "--requests", "3", "--warmup", "0",
                                   "--mode", "gpu", "--per-request", "--quiet")
    assert code == 0
    assert [line["event"] for line in lines] == ["bench_start", "request", "request",
                                                 "request", "summary"]
    assert {headers["x-omnia-mode"] for headers in engine.received} == {"gpu"}


def test_requests_and_a_duration_together_are_a_usage_mistake(capsys):
    with pytest.raises(SystemExit) as exited:
        cli.main(["bench", "--model", "qwen", "--requests", "4", "--duration", "2"])
    assert exited.value.code == 2
    assert json.loads(capsys.readouterr().out.splitlines()[0])["code"] == "usage"


def test_a_plan_that_cannot_run_is_a_usage_failure(capsys):
    code, lines, _err = _bench(capsys, "http://127.0.0.1:1", "--concurrency", "0")
    assert code == 2 and lines[-1] == {"event": "error", "code": "usage",
                                       "message": "the concurrency is 1 or more"}


def test_an_engine_that_always_refuses_is_bench_failed(capsys):
    with FakeStreamingEngine(status=503, error_code="queue_full") as engine:
        code, lines, _err = _bench(capsys, engine.url, "--requests", "4", "--quiet")
    assert code == 1
    assert _summary(lines)["requests"]["errors"] == {"queue_full": 4}
    assert lines[-1]["event"] == "error" and lines[-1]["code"] == "bench_failed"


def test_nothing_listening_is_bench_failed(capsys):
    code, lines, _err = _bench(capsys, f"http://127.0.0.1:{free_port()}", "--requests", "2",
                               "--warmup", "0", "--quiet")
    assert code == 1 and _summary(lines)["requests"]["errors"] == {"connection_refused": 2}


def test_the_key_is_read_from_the_environment_and_never_printed(capsys, monkeypatch):
    monkeypatch.setenv("OMNIA_INFER_API_KEY", KEY)
    with FakeStreamingEngine() as engine:
        code, _lines, _err = _bench(capsys, engine.url, "--requests", "2", "--per-request")
        out_err = capsys.readouterr()
    assert code == 0
    assert {headers["authorization"] for headers in engine.received} == {f"Bearer {KEY}"}
    assert KEY not in json.dumps(_lines) and KEY not in _err
    assert KEY not in out_err.out + out_err.err


def test_the_prompt_can_come_from_a_file(capsys, tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("a prompt from a file", encoding="utf-8")
    with FakeStreamingEngine() as engine:
        code, lines, _err = _bench(capsys, engine.url, "--requests", "1",
                                   "--prompt-file", str(prompt), "--quiet")
    assert code == 0 and lines[0]["prompt_chars"] == len("a prompt from a file")


def test_a_prompt_file_it_cannot_read_is_a_usage_mistake(capsys, tmp_path):
    code, lines, _err = _bench(capsys, "http://127.0.0.1:1", "--prompt-file",
                               str(tmp_path / "missing.txt"))
    assert code == 2 and lines[-1]["code"] == "usage" and "--prompt-file" in lines[-1]["message"]


def test_a_duration_runs_until_it_is_up(capsys):
    with FakeStreamingEngine(delay=0.001) as engine:
        code, lines, _err = _bench(capsys, engine.url, "--duration", "0.2", "--warmup", "0",
                                   "--max-tokens", "4", "--quiet")
    assert code == 0
    assert lines[0]["event"] == "bench_start" and lines[0]["requests"] is None
    assert lines[0]["duration_s"] == 0.2 and _summary(lines)["requests"]["completed"] > 0


def test_an_interrupted_run_prints_its_summary_and_exits_130(capsys, monkeypatch):
    from omnia_infer.inference.bench import BenchRunner
    from omnia_infer.inference.bench.runner import BenchResult

    monkeypatch.setattr(BenchRunner, "run", lambda self: BenchResult((), 0.0, 1.0, True))
    code, lines, _err = _bench(capsys, "http://127.0.0.1:1", "--quiet")
    assert code == 130 and _summary(lines)["interrupted"] is True


def test_a_baseline_runs_first_and_the_overhead_is_reported(capsys):
    with FakeStreamingEngine() as base, FakeStreamingEngine(delay=0.002) as gateway:
        code, lines, err = _bench(capsys, gateway.url, "--baseline-url", base.url,
                                  "--requests", "4", "--mode", "gpu")
    assert code == 0
    assert [line["event"] for line in lines] == ["bench_start", "summary", "bench_start",
                                                 "summary", "overhead"]
    assert lines[0]["url"] == base.url and lines[2]["url"] == gateway.url
    assert set(lines[-1]) == {"event", "ttft_p50_ms", "ttft_p99_ms", "e2e_p99_ms",
                              "share_of_p99_ttft", "trigger_met"}
    assert "x-omnia-mode" not in {k.lower() for h in base.received for k in h}
    assert "overhead" in err
