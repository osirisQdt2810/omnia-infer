"""``WhisperApp.handle()``: the real bug — ``headers`` reaches it as a plain, lowercase-keyed
``dict`` (the gateway forwards every header ASGI-style, as ``"content-type"``, never
``http.client.HTTPMessage``'s own case-insensitive lookup), so a capitalised ``"Content-Type"``
lookup on it always missed, and every transcription was refused as "expected
multipart/form-data"."""

from __future__ import annotations

import httpx
import pytest

from omnia_infer.workers.server import RequestError as WorkerRequestError
from omnia_infer.workers.stt import FasterWhisperRecogniser, MlxRecogniser
from omnia_infer.workers.stt import app as app_module
from omnia_infer.workers.stt.app import WhisperApp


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


class TestEngineFlag:
    _ARGV = ["--model-dir", "/models/stt/whisper-small", "--model-id", "whisper-small",
             "--port", "8123"]

    def test_the_default_is_faster_whisper(self):
        recogniser = app_module.recogniser_for(app_module.parse_args(self._ARGV))
        assert isinstance(recogniser, FasterWhisperRecogniser)
        assert (recogniser.model_dir, recogniser.device, recogniser.compute_type) == (
            "/models/stt/whisper-small", "cpu", "int8")

    def test_the_engine_flag_picks_its_builder(self, monkeypatch):
        built = []
        monkeypatch.setitem(app_module._RECOGNISERS, "faster_whisper",
                            lambda namespace: built.append(namespace.model_dir) or "recogniser")

        recogniser = app_module.recogniser_for(
            app_module.parse_args(["--engine", "faster_whisper", *self._ARGV]))

        assert (recogniser, built) == ("recogniser", ["/models/stt/whisper-small"])

    def test_an_unknown_engine_is_refused(self):
        with pytest.raises(SystemExit):
            app_module.parse_args(["--engine", "nope", *self._ARGV])

    def test_mlx_whisper_builds_the_metal_recogniser_with_its_cache_limit(self):
        recogniser = app_module.recogniser_for(app_module.parse_args(
            ["--engine", "mlx_whisper", "--cache-limit-mib", "64", *self._ARGV]))
        assert isinstance(recogniser, MlxRecogniser)
        assert (recogniser.model_dir, recogniser.cache_limit_mib) == (
            "/models/stt/whisper-small", 64)
