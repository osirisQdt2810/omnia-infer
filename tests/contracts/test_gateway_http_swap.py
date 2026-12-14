"""The gateway worker's HTTP transcript vectors (1.1, D44), replayed against a gateway worker
EXECUTABLE: every request of ``contracts/conformance/gateway/v1/http/`` answered with the status,
the headers that matter (``Content-Type``, ``Retry-After``, ``X-Request-Id``, ``WWW-Authenticate``)
and the body the Python worker answered when they were recorded
(``scripts/contracts/record_gateway_http.py``; ``OMNIA_INFER_UPDATE_GOLDEN=1`` records them here
too, with the Python worker). The worker is whatever ``OMNIA_INFER_GATEWAY_COMMAND`` names, else
omnia-infer's own: two implementations of the request path kept in step by the same bytes.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from omnia_infer.server.bootstrap.commands.node.gateway import COMMAND_ENV
from tests.fakes.gateway_http import SCRIPT, VECTORS, HttpVectors

pytestmark = pytest.mark.timeout(300)
FILES = sorted(VECTORS.glob("*.jsonl"))


@pytest.fixture(autouse=True)
def gateway_command(monkeypatch):
    """The executable under test: the outside's, else this Python's ``-m omnia_infer``."""
    monkeypatch.setenv(COMMAND_ENV, os.environ.get(COMMAND_ENV) or json.dumps(
        [sys.executable, "-m", "omnia_infer"]))


def test_every_scripted_session_has_its_vectors():
    assert {path.stem for path in FILES} == set(SCRIPT)


def _code(body: str) -> object:
    try:
        return json.loads(body)["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return body


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
async def test_a_worker_answers_every_request_as_recorded(tmp_path, path: Path):
    setup, steps = HttpVectors.read(path)
    if os.environ.get("OMNIA_INFER_UPDATE_GOLDEN") == "1":
        script_setup, script_steps = SCRIPT[path.stem]
        os.environ.pop(COMMAND_ENV, None)
        answers = await HttpVectors.run(tmp_path, script_setup, script_steps)
        HttpVectors.write(path, script_setup, script_steps, answers)
        setup, steps = HttpVectors.read(path)
    answers = await HttpVectors.run(tmp_path / "replay", setup, steps)
    for step, answer in zip(steps, answers, strict=True):
        expected = step["expect"]
        assert answer["status"] == expected["status"], step["name"]
        assert answer["headers"] == expected["headers"], step["name"]
        if step.get("compare") == "code":
            assert _code(answer["body"]) == _code(expected["body"]), step["name"]
        else:
            assert answer["body"] == expected["body"], step["name"]
