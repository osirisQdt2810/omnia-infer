"""``bench --shared-prefix CHARS --prefix-groups N``: the flags reach the plan, the run says
them, and every request carries its long shared prompt."""

from __future__ import annotations

import json

import pytest

from omnia_infer import cli
from tests.bootstrap.commands.tools.bench.load.fake_engine import FakeStreamingEngine


def test_the_flags_reach_the_plan_and_the_requests(capsys):
    with FakeStreamingEngine() as engine:
        code = cli.main(["bench", "--url", engine.url, "--model", "qwen", "--requests", "4",
                         "--warmup", "1", "--quiet", "--shared-prefix", "3000",
                         "--prefix-groups", "3"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert code == 0
    assert (lines[0]["shared_prefix"], lines[0]["prefix_groups"]) == (3000, 3)
    assert len(engine.received) == 5
    assert all(int(headers["content-length"]) > 3000 for headers in engine.received)


def test_groups_without_a_prefix_are_a_usage_mistake(capsys):
    code = cli.main(["bench", "--model", "qwen", "--prefix-groups", "2"])
    assert code == 2
    assert json.loads(capsys.readouterr().out.splitlines()[0])["code"] == "usage"


@pytest.mark.parametrize("flag", ["--shared-prefix", "--prefix-groups"])
def test_they_take_a_whole_number(flag, capsys):
    with pytest.raises(SystemExit) as exited:
        cli.main(["bench", "--model", "qwen", flag, "many"])
    assert exited.value.code == 2
