"""The voice-activity api: one route over the open listens."""

from __future__ import annotations

import json

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.vad.worker.api import VoiceActivityApi
from omnia_infer.engines.worker.server import RequestError


def _post(api, fields, path="/v1/audio/activity"):
    content_type, body = MultipartForm({k: [v] for k, v in fields.items()}, {}).encode("b")
    return api.handle("POST", path, {"content-type": content_type}, body)


def test_it_opens_a_listen_over_its_one_route(detector):
    pytest.importorskip("numpy")
    api = VoiceActivityApi(detector)
    status, body, content_type = _post(api, {"op": "open", "session": "a"})
    assert (status, content_type) == (200, "application/json")
    assert json.loads(body)["model"] == "fake" and api.sessions.open_count == 1


def test_another_route_and_a_bad_call_are_refused(detector):
    api = VoiceActivityApi(detector)
    with pytest.raises(RequestError, match="no route"):
        _post(api, {}, "/v1/audio/speech")
    with pytest.raises(RequestError, match="names its session"):
        _post(api, {"op": "open"})
