"""The coordinator side of the agent protocol against ``contracts/conformance/agent/v1/
scenarios/``: each scripted exchange replayed over HTTP against the control app, the control
service and the directory, on a clock the scenario moves (D16)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from omnia_infer.inference.agents.coordinator import AgentDirectory
from omnia_infer.server.api.agent_app import AgentApp
from omnia_infer.server.services.agent_control import AgentControl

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
    assert len(SCENARIOS) >= 8


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
async def test_each_scenario_replays(path):
    clock = Clock()
    directory = AgentDirectory(clock=clock, poll_seconds=0.01, epoch_start=1)
    app = AgentApp(AgentControl(directory, SECRET)).build()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            step = json.loads(line)
            if "advance_leases" in step:
                clock.now += step["advance_leases"] * directory.lease_seconds
                directory.expire()
                continue
            if "call" not in step:
                continue
            secret = step.get("secret", SECRET)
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
