"""``WhisperApp.handle()``: the real bug — ``headers`` reaches it as a plain, lowercase-keyed
``dict`` (the gateway forwards every header ASGI-style, as ``"content-type"``, never
``http.client.HTTPMessage``'s own case-insensitive lookup), so a capitalised ``"Content-Type"``
lookup on it always missed, and every transcription was refused as "expected
multipart/form-data"."""

from __future__ import annotations

import httpx
import pytest

from omnia_infer.workers.common import RequestError as WorkerRequestError
from omnia_infer.workers.stt.whisper_main import WhisperApp


class _FakeWorker:
    loaded = True

    def __init__(self):
        self.forms = []

    def transcribe(self, form):
        self.forms.append(form)
        return "json", {"text": form.get("model")}


def _multipart_request():
    request = httpx.Request("POST", "http://x/", data={"model": "whisper-small.en"},
                            files={"file": ("a.wav", b"RIFF....WAVE", "audio/wav")})
    return request.headers["content-type"], request.read()


@pytest.mark.parametrize("header_name", ["content-type", "Content-Type", "CONTENT-TYPE"])
def test_the_content_type_header_is_matched_case_insensitively(header_name):
    content_type, body = _multipart_request()
    worker = _FakeWorker()
    app = WhisperApp(worker)

    status, payload, response_content_type = app.handle(
        "POST", "/v1/audio/transcriptions", {header_name: content_type}, body)

    assert status == 200
    assert response_content_type == "application/json"
    assert worker.forms[0].get("model") == "whisper-small.en"
    assert b"whisper-small.en" in payload


def test_no_content_type_header_at_all_is_refused_not_misrouted():
    _content_type, body = _multipart_request()
    app = WhisperApp(_FakeWorker())

    with pytest.raises(WorkerRequestError, match="multipart/form-data"):
        app.handle("POST", "/v1/audio/transcriptions", {}, body)
