"""The coordinator side of the agent protocol against ``contracts/conformance/agent/v1/
scenarios/``: each scripted exchange replayed over HTTP against the control app, the control
service and the directory, on a clock the scenario moves (D16). A scenario whose header line
names ``credentials`` is a nodes' listener: each node gets a token, and its ``terms`` and
``node_lease_seconds`` are the directory's."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from omnia_infer.inference.agents.coordinator import AgentDirectory, NodeTerms
from omnia_infer.server.api.agent_app import AgentApp
from omnia_infer.server.services.agent_control import AgentControl, NodeTokens, RunSecret
from omnia_infer.server.services.tenancy.tokens import TokenStore

SCENARIOS = sorted((Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "agent"
                    / "v1" / "scenarios").glob("*.jsonl"))
SECRET = "the-run-secret"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def contains(answer, expected) -> bool:
    """Whether ``answer`` holds ``expected``: every key of an object, every item of a list."""
    if isinstance(expected, dict):
        return isinstance(answer, dict) and all(
            key in answer and contains(answer[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        return isinstance(answer, list) and len(answer) == len(expected) and all(
            contains(a, e) for a, e in zip(answer, expected, strict=True))
    return answer == expected


def test_there_are_scenarios():
    assert len(SCENARIOS) >= 13
    assert sum(1 for p in SCENARIOS if '"credentials"' in p.read_text(encoding="utf-8")) >= 5


def _coordinator(lines: list[dict], tmp_path) -> tuple[AgentDirectory, AgentControl, dict, Clock]:
    """The directory and control service a scenario replays against, and each credential's
    bearer by name (``run`` for the run's secret)."""
    clock = Clock()
    header = next((line for line in lines if "credentials" in line), None)
    if header is None:
        directory = AgentDirectory(clock=clock, poll_seconds=0.01, epoch_start=1)
        return directory, AgentControl(directory, RunSecret(SECRET)), {"run": SECRET}, clock
    store = TokenStore(tmp_path / "node_tokens.json")
    bearers = {name: store.issue(name.removeprefix("node:")) for name in header["credentials"]}
    directory = AgentDirectory(clock=clock, poll_seconds=0.01, epoch_start=1,
                               node_lease_seconds=header.get("node_lease_seconds", 5.0),
                               terms=NodeTerms(**header["terms"]))
    return directory, AgentControl(directory, NodeTokens(store)), bearers, clock


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
async def test_each_scenario_replays(path, tmp_path):
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    directory, control, bearers, clock = _coordinator(lines, tmp_path)
    lease = directory.node_lease_seconds if "run" not in bearers else directory.lease_seconds
    app = AgentApp(control).build()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        for number, step in enumerate(lines, 1):
            if "advance_leases" in step:
                clock.now += step["advance_leases"] * lease
                directory.expire()
                continue
            if "call" not in step:
                continue
            secret = step.get("secret", bearers[step.get("as", next(iter(bearers)))])
            headers = {"Authorization": f"Bearer {secret}"} if secret else {}
            content = step["raw"].encode() if "raw" in step else json.dumps(step["body"]).encode()
            response = await client.post(step["call"], content=content, headers=headers)
            where = f"{path.name}:{number}"
            assert response.status_code == step["status"], (where, response.text)
            assert contains(response.json(), step["reply"]), (where, response.json())
            if "reply_keys" in step:
                assert sorted(response.json()) == sorted(step["reply_keys"]), where


def test_contains_is_strict_on_lists_and_values():
    assert contains({"a": 1, "b": [{"c": 2, "d": 3}]}, {"b": [{"c": 2}]})
    assert not contains({"b": [{"c": 2}, {"c": 3}]}, {"b": [{"c": 2}]})
    assert not contains({"a": 1}, {"a": 2}) and not contains({}, {"a": None})
