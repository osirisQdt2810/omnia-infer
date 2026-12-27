"""``SpeechApp.handle()``: the real bug — ``headers`` reaches it as a plain, lowercase-keyed
``dict`` (the gateway forwards every header ASGI-style, as ``"content-type"``, never
``http.client.HTTPMessage``'s own case-insensitive lookup), so a capitalised ``"Content-Type"``
lookup on it always missed, and every transcription was refused as "expected
multipart/form-data"."""

from __future__ import annotations

import httpx
import pytest

from omnia_infer.engines.stt.backends.faster_whisper.worker.recogniser import (
    FasterWhisperRecogniser,
)
from omnia_infer.engines.stt.backends.mlx_whisper.worker.recogniser import MlxRecogniser
from omnia_infer.engines.stt.worker import app as app_module
from omnia_infer.engines.stt.worker.app import SpeechApp
from omnia_infer.engines.worker.server import RequestError as WorkerRequestError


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
    app = SpeechApp(worker)

    status, payload, response_content_type = app.handle(
        "POST", "/v1/audio/transcriptions", {header_name: content_type}, body)

    assert status == 200
    assert response_content_type == "application/json"
    assert worker.forms[0].get("model") == "whisper-small.en"
    assert b"whisper-small.en" in payload


def test_a_stream_call_goes_to_the_sessions():
    """1.5: ``POST /v1/audio/stream`` reaches the worker's ``StreamSessions``."""

    class _Sessions:
        def __init__(self):
            self.forms = []

        def handle(self, form):
            self.forms.append(form)
            return {"session": form.get("session"), "text": "how do"}

    request = httpx.Request("POST", "http://x/", data={"session": "s1", "op": "feed"},
                            files={"file": ("a.bin", b"\x00\x00", "application/octet-stream")})
    sessions = _Sessions()
    app = SpeechApp(_FakeWorker(), sessions)

    status, payload, content_type = app.handle(
        "POST", "/v1/audio/stream", {"content-type": request.headers["content-type"]},
        request.read())

    assert (status, content_type) == (200, "application/json")
    assert b'"how do"' in payload and sessions.forms[0].files["file"] == b"\x00\x00"


def test_no_content_type_header_at_all_is_refused_not_misrouted():
    _content_type, body = _multipart_request()
    app = SpeechApp(_FakeWorker())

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

    def test_the_engine_flag_picks_its_recogniser_s_from_args(self, monkeypatch):
        built = []

        class _Fake:
            @classmethod
            def from_args(cls, namespace):
                built.append(namespace.model_dir)
                return "recogniser"

        monkeypatch.setitem(app_module.RECOGNISERS, "faster_whisper", _Fake)

        recogniser = app_module.recogniser_for(
            app_module.parse_args(["--engine", "faster_whisper", *self._ARGV]))

        assert (recogniser, built) == ("recogniser", ["/models/stt/whisper-small"])

    def test_the_additional_config_reaches_the_recogniser_s_tables(self):
        recogniser = app_module.recogniser_for(app_module.parse_args(
            ["--additional-config", '{"stt.faster_whisper": {"x": 1}}', *self._ARGV]))
        assert dict(recogniser.tables) == {"stt.faster_whisper": {"x": 1}}

    @pytest.mark.parametrize("raw", ["{nope", "[1, 2]"])
    def test_an_additional_config_that_is_no_json_object_stops_the_worker(self, raw):
        with pytest.raises(SystemExit, match="additional-config"):
            app_module.recogniser_for(app_module.parse_args(
                ["--additional-config", raw, *self._ARGV]))

    def test_an_unknown_engine_is_refused(self):
        with pytest.raises(SystemExit):
            app_module.parse_args(["--engine", "nope", *self._ARGV])

    def test_mlx_whisper_builds_the_metal_recogniser_with_its_cache_limit(self):
        recogniser = app_module.recogniser_for(app_module.parse_args(
            ["--engine", "mlx_whisper", "--cache-limit-mib", "64", *self._ARGV]))
        assert isinstance(recogniser, MlxRecogniser)
        assert (recogniser.model_dir, recogniser.cache_limit_mib) == (
            "/models/stt/whisper-small", 64)


class TestPhonemes:
    _ARGV = ["--model-dir", "/models/stt/wav2vec2-phonemes-large", "--model-id",
             "wav2vec2-phonemes-large", "--port", "8123"]

    def test_a_phoneme_recogniser_gets_the_g2p_its_flag_names(self):
        from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes import CmudictPhonemizer

        namespace = app_module.parse_args(["--engine", "wav2vec2_onnx", "--g2p", "cmudict",
                                           *self._ARGV])
        phonemizer = app_module.phonemizer_for(namespace, app_module.recogniser_for(namespace))

        assert isinstance(phonemizer, CmudictPhonemizer)
        assert phonemizer.path.as_posix().endswith("wav2vec2-phonemes-large/g2p/cmudict.dict")

    def test_a_word_recogniser_gets_none(self):
        namespace = app_module.parse_args(self._ARGV)
        assert app_module.phonemizer_for(namespace, app_module.recogniser_for(namespace)) is None

    def test_the_g2p_and_language_flags(self):
        namespace = app_module.parse_args(["--language", "en", *self._ARGV])
        assert (namespace.g2p, namespace.language) == ("auto", "en")
        with pytest.raises(SystemExit):
            app_module.parse_args(["--g2p", "gruut", *self._ARGV])


class _FakeScoringWorker(_FakeWorker):
    def score(self, form):
        return {"model": "whisper-base", "scores": [{"text": c, "logprob": -1.0, "tokens": 1}
                                                    for c in form.all("candidates")]}


def test_the_score_route_reaches_the_worker_s_score_as_json():
    request = httpx.Request("POST", "http://x/", data={"model": "whisper-base",
                                                       "candidates": ["pounce", "pounds"]},
                            files={"file": ("a.wav", b"RIFF....WAVE", "audio/wav")})
    app = SpeechApp(_FakeScoringWorker())

    status, payload, content_type = app.handle(
        "POST", "/v1/audio/score", {"content-type": request.headers["content-type"]},
        request.read())

    assert (status, content_type) == (200, "application/json")
    assert b'"pounds"' in payload and b'"pounce"' in payload


def test_another_route_is_refused():
    with pytest.raises(WorkerRequestError, match="no route"):
        SpeechApp(_FakeWorker()).handle("POST", "/v1/audio/speech", {}, b"")
