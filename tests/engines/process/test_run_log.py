"""One model's log: each run under its own header, and a failure reports its own run only."""

from __future__ import annotations

from omnia_infer.engines.process import RunLog


def test_a_failure_reports_the_lines_of_its_own_run(tmp_path):
    log = RunLog(tmp_path / "logs", "m")
    with log.run("cpu:0") as out:
        out.write(b"error: an earlier run failed\n")
    with log.run("cpu:0") as out:
        out.write(b"error: this run failed\n")
    assert "this run failed" in log.failure_summary()
    assert "earlier" not in log.failure_summary()
    assert log.path.read_text().count("=== m on cpu:0 at ") == 2
