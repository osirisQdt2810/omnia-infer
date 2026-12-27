"""The voice-activity front: one route over the open listens."""

from __future__ import annotations

import json

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.vad.worker.front import ActivityFront
from omnia_infer.engines.worker.server import RequestError


def _post(front, fields, path="/v1/audio/activity"):
    content_type, body = MultipartForm({k: [v] for k, v in fields.items()}, {}).encode("b")
    return front.handle("POST", path, {"content-type": content_type}, body)


def test_it_opens_a_listen_over_its_one_route(detector):
    pytest.importorskip("numpy")
    front = ActivityFront(detector)
    status, body, content_type = _post(front, {"op": "open", "session": "a"})
    assert (status, content_type) == (200, "application/json")
    assert json.loads(body)["model"] == "fake" and front.sessions.open_count == 1


def test_another_route_and_a_bad_call_are_refused(detector):
    front = ActivityFront(detector)
    with pytest.raises(RequestError, match="no route"):
        _post(front, {}, "/v1/audio/speech")
    with pytest.raises(RequestError, match="names its session"):
        _post(front, {"op": "open"})
