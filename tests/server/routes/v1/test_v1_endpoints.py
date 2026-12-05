"""Which kind of model a /v1 path is for, and the paths under images and audio that are not served."""

from __future__ import annotations

import json

from omnia_infer.server.routes.v1 import V1Endpoints


def test_each_first_segment_names_its_kind_and_anything_else_is_text():
    endpoints = V1Endpoints.default()
    assert endpoints.kind_of(["images", "generations"]) == "image"
    assert endpoints.kind_of(["audio", "transcriptions"]) == "stt"
    assert endpoints.kind_of(["chat", "completions"]) == "text"


def test_only_the_served_path_under_a_segment_passes():
    endpoints = V1Endpoints.default()
    assert endpoints.refusal(["audio", "transcriptions"]) is None
    assert endpoints.refusal(["chat", "completions"]) is None
    refused = endpoints.refusal(["audio", "speech"])
    assert refused.status_code == 404
    assert json.loads(refused.body) == {"error": {
        "message": "/v1/audio/speech is not served here; speech is recognised at "
                   "/v1/audio/transcriptions", "type": "not_found"}}
