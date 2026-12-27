"""``python -m omnia_infer.engines.vad.worker``'s front: one route, refused until the model has
loaded, and the command line's detector."""

from __future__ import annotations

import json

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.vad.worker.app import ActivityApp, parse_args
from omnia_infer.engines.vad.worker.sessions import ActivitySessions
from omnia_infer.engines.worker.server import RequestError as WorkerRequestError

_ROUTE = "/v1/audio/activity"


def _post(app, fields, path=_ROUTE):
    content_type, body = MultipartForm({k: [v] for k, v in fields.items()}, {}).encode("b")
    return app.handle("POST", path, {"content-type": content_type}, body)


def test_it_opens_a_listen_over_its_one_route(detector):
    pytest.importorskip("numpy")
    app = ActivityApp(ActivitySessions("silero-vad", detector))
    status, body, content_type = _post(app, {"op": "open", "session": "a"})
    assert (status, content_type) == (200, "application/json")
    assert json.loads(body)["model"] == "silero-vad" and app.ready()


def test_another_route_a_bad_call_and_a_loading_model_are_refused(detector):
    app = ActivityApp(ActivitySessions("m", detector))
    with pytest.raises(WorkerRequestError, match="no route"):
        _post(app, {}, "/v1/audio/speech")
    with pytest.raises(WorkerRequestError, match="names its session"):
        _post(app, {"op": "open"})
    detector.done = False
    assert not app.ready()
    with pytest.raises(WorkerRequestError, match="still loading"):
        _post(app, {"op": "open", "session": "a"})


def test_the_command_line_names_the_detector():
    common = ["--model-dir", "d", "--model-id", "m", "--port", "1"]
    assert parse_args(common).detector == "auto"
    assert parse_args([*common, "--detector", "silero"]).detector == "silero"
    with pytest.raises(SystemExit):
        parse_args([*common, "--detector", "other"])
