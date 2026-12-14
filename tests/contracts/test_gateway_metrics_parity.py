"""Metrics parity (1.1, D44): after the same session, a gateway worker EXECUTABLE's metrics (the
``MetricsSnapshot`` families a scrape pulls) hold the same families, in the same order, of the
same kind and help, with the same label names, as omnia-infer's own Python worker's; the values
may differ. The worker is whatever ``OMNIA_INFER_GATEWAY_COMMAND`` names, else the Python
worker (then the suite checks itself).
"""

from __future__ import annotations

import json
import os
import sys

import pytest

from omnia_infer.server.bootstrap.commands.node.gateway import COMMAND_ENV
from tests.fakes.gateway_http import HttpVectors

pytestmark = pytest.mark.timeout(300)
PYTHON = json.dumps([sys.executable, "-m", "omnia_infer"])
SETUP = {"config": '[tenants]\n\n[tenants."user"]\nconcurrent = 4\n',
         "pools": [{"model": "chat-model", "answers": "reply"},
                   {"model": "full-model", "answers": "queue_full"}],
         "tokens": [{"name": "user"}]}


def _chat(model: str = "chat-model", **extra) -> dict:
    body = {"model": model, "max_tokens": 2, "messages": [{"role": "user", "content": "hi"}],
            **extra}
    return {"method": "POST", "path": "/v1/chat/completions", "token": "user", "body": body}


STEPS = [_chat(), _chat(), _chat(stream=True), _chat(stream=True), _chat("full-model"),
         {**_chat(), "token": "wrong"}, {"method": "GET", "path": "/health"}]


def _shape(processes) -> tuple[list, dict]:
    """The families' names, kinds and helps in their order, and each one's label names, over
    every worker."""
    order, labels = [], {}
    for process in processes:
        for family in process.families:
            key = (family.name, family.kind, family.help)
            if key not in order:
                order.append(key)
            labels.setdefault(family.name, set()).update(
                tuple(label.name for label in sample.labels) for sample in family.samples)
    return order, labels


async def test_a_worker_keeps_the_python_workers_families_and_labels(tmp_path, monkeypatch):
    command = os.environ.get(COMMAND_ENV) or PYTHON
    monkeypatch.setenv(COMMAND_ENV, PYTHON)
    expected = _shape(await HttpVectors.families(tmp_path / "python", SETUP, STEPS))
    monkeypatch.setenv(COMMAND_ENV, command)
    measured = _shape(await HttpVectors.families(tmp_path / "worker", SETUP, STEPS))
    assert [name for name, _kind, _help in measured[0]] == [
        name for name, _kind, _help in expected[0]]
    assert measured[0] == expected[0]
    assert measured[1] == expected[1]
    assert "omnia_infer_gateway_worker_info" in measured[1]
