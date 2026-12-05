"""The speech worker's HTTP surface, with a fake faster_whisper: no model, no audio stack."""

from __future__ import annotations

import sys
import types

import pytest
from fastapi.testclient import TestClient

from omnia_infer import forms
from omnia_infer.workers import whisper_server
from omnia_infer.workers.whisper_server import WhisperWorker, create_app, patch_av_open


class Word:
    def __init__(self, word, start, end, probability):
        self.word, self.start, self.end, self.probability = word, start, end, probability


class Segment:
    def __init__(self, text, start, end, avg_logprob, words=(), no_speech_prob=0.01):
        self.text, self.start, self.end, self.avg_logprob = text, start, end, avg_logprob
        self.words, self.no_speech_prob = list(words), no_speech_prob
        self.seek, self.tokens, self.temperature, self.compression_ratio = (
            0, [50363, 33, 13], 0.0, 0.4)


class FakeModel:
    """Answers every clip with the segments the test set, and records what it was asked."""

    segments: list = []
    created: list = []
    asked: list = []

    def __init__(self, model_dir, *, device, compute_type, cpu_threads):
        FakeModel.created.append((model_dir, device, compute_type, cpu_threads))

    def transcribe(self, samples, **options):
        FakeModel.asked.append(options)
        info = types.SimpleNamespace(language="en", duration=len(samples) / 16000)

        def generate():
            yield from FakeModel.segments
        return generate(), info


def decode_audio(handle, sampling_rate):
    """``seconds=N`` stands for N seconds of audio; anything else is not audio."""
    data = handle.read()
    if not data.startswith(b"seconds="):
        raise ValueError("Invalid data found when processing input")
    return [0.0] * int(float(data[8:]) * sampling_rate)


@pytest.fixture
def fake_engine(monkeypatch):
    module = types.SimpleNamespace(WhisperModel=FakeModel, decode_audio=decode_audio)
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    monkeypatch.setitem(sys.modules, "av", types.SimpleNamespace(open=lambda *a, **k: None))
    FakeModel.segments = [Segment(" B.", 0.0, 0.6, -0.1,
                                  [Word(" B.", 0.1, 0.5, 0.91234)])]
    FakeModel.created, FakeModel.asked = [], []
    return FakeModel


def _client(model_id="whisper-small.en", load=True):
    worker = WhisperWorker("/models/w", model_id, device="cpu", compute_type="int8")
    if load:
        worker.load()
    return TestClient(create_app(worker))


def _post(client, seconds=0.8, **data):
    audio = data.pop("audio", f"seconds={seconds}".encode())
    return client.post("/v1/audio/transcriptions", data={"model": "whisper-1", **data},
                       files={"file": ("a.wav", audio, "audio/wav")})


class TestTheReply:
    def test_json_is_openais_text_with_more_beside_it(self, fake_engine):
        r = _post(_client())
        assert r.status_code == 200
        assert r.json() == {"text": "B.", "language": "en", "confidence": 0.905,
                            "model": "whisper-small.en", "duration": 0.8}

    def test_text_is_the_text_alone(self, fake_engine):
        r = _post(_client(), response_format="text")
        assert r.status_code == 200 and r.text == "B."

    def test_verbose_json_has_segments_and_words_when_asked(self, fake_engine):
        r = _post(_client(), response_format="verbose_json",
                  **{"timestamp_granularities[]": ["word", "segment"]})
        body = r.json()
        assert body["task"] == "transcribe" and body["text"] == "B."
        assert body["segments"] == [{"id": 0, "seek": 0, "start": 0.0, "end": 0.6,
                                     "text": "B.", "tokens": [50363, 33, 13],
                                     "temperature": 0.0, "avg_logprob": -0.1,
                                     "compression_ratio": 0.4, "no_speech_prob": 0.01,
                                     "confidence": 0.905}]
        # The same row as Omnia's local speech server, so one reader parses both.
        assert body["words"] == [{"word": "B.", "start": 0.1, "end": 0.5,
                                  "probability": 0.912}]
        assert fake_engine.asked[-1]["word_timestamps"] is True

    @pytest.mark.parametrize("value", ["true", "1", "True"])
    def test_word_timestamps_true_asks_for_words_too(self, fake_engine, value):
        body = _post(_client(), response_format="verbose_json", word_timestamps=value).json()
        assert body["words"][0]["word"] == "B."

    def test_without_words_asked_there_are_none(self, fake_engine):
        body = _post(_client(), response_format="verbose_json").json()
        assert "words" not in body and fake_engine.asked[-1]["word_timestamps"] is False

    def test_silence_is_an_empty_text_not_an_error(self, fake_engine):
        fake_engine.segments = []
        r = _post(_client())
        assert r.status_code == 200 and r.json()["text"] == "" and r.json()["confidence"] is None


class TestWhatTheModelIsAsked:
    def test_prompt_and_language_reach_it(self, fake_engine):
        _post(_client("whisper-small"), prompt="letters of the alphabet", language="fr",
              temperature="0.2")
        asked = fake_engine.asked[-1]
        assert asked["initial_prompt"] == "letters of the alphabet"
        assert asked["language"] == "fr" and asked["temperature"] == 0.2
        assert asked["beam_size"] == 5

    def test_an_english_only_model_is_always_asked_for_english(self, fake_engine):
        _post(_client("whisper-small.en"), language="fr")
        assert fake_engine.asked[-1]["language"] == "en"

    def test_a_clip_under_one_and_a_half_seconds_skips_vad(self, fake_engine):
        client = _client()
        _post(client, seconds=0.8)
        assert fake_engine.asked[-1]["vad_filter"] is False
        _post(client, seconds=1.49)
        assert fake_engine.asked[-1]["vad_filter"] is False
        _post(client, seconds=1.5)
        assert fake_engine.asked[-1]["vad_filter"] is True

    def test_it_loads_the_folder_on_the_device_and_precision_given(self, fake_engine):
        _client()
        assert fake_engine.created == [("/models/w", "cpu", "int8", 0)]


class TestRefusals:
    def test_an_empty_file_is_a_400(self, fake_engine):
        r = _post(_client(), audio=b"")
        assert r.status_code == 400 and "no audio file" in r.json()["error"]["message"]

    def test_a_file_that_is_not_audio_is_a_400(self, fake_engine):
        r = _post(_client(), audio=b"not audio")
        assert r.status_code == 400 and "not audio this server can decode" in r.json()["error"]["message"]

    @pytest.mark.parametrize("fmt", ["srt", "vtt", "xml"])
    def test_an_unknown_format_is_a_400_naming_the_supported_ones(self, fake_engine, fmt):
        r = _post(_client(), response_format=fmt)
        assert r.status_code == 400
        assert "json, text, verbose_json" in r.json()["error"]["message"]

    def test_a_bad_temperature_is_a_400(self, fake_engine):
        assert _post(_client(), temperature="warm").status_code == 400

    def test_a_body_over_the_cap_is_a_413(self, fake_engine, monkeypatch):
        monkeypatch.setattr(forms, "MAX_BODY_BYTES", 100)
        r = _post(_client(), audio=b"seconds=1" + b"0" * 200)
        assert r.status_code == 413

    def test_a_form_that_is_not_multipart_is_a_400(self, fake_engine):
        r = _client().post("/v1/audio/transcriptions", json={"model": "whisper-1"})
        assert r.status_code == 400


class TestHealth:
    def test_it_is_503_until_the_model_has_loaded(self, fake_engine):
        assert _client(load=False).get("/health").status_code == 503
        assert _client().get("/health").json() == {"ok": True, "loaded": True,
                                                   "model": "whisper-small.en"}

    def test_a_request_before_the_model_loads_is_a_503(self, fake_engine):
        assert _post(_client(load=False)).status_code == 503


class TestPyAvCompat:
    def test_metadata_errors_is_dropped_only_when_pyav_refuses_it(self):
        calls = []

        def strict_open(*args, **kwargs):
            calls.append(kwargs)
            if "metadata_errors" in kwargs:
                raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
            return "container"

        av = types.SimpleNamespace(open=strict_open)
        patch_av_open(av)
        patch_av_open(av)  # idempotent
        assert av.open("a.wav", metadata_errors="ignore") == "container"
        assert calls == [{"metadata_errors": "ignore"}, {}]

    def test_another_type_error_propagates(self):
        def broken(*args, **kwargs):
            raise TypeError("something else")

        av = types.SimpleNamespace(open=broken)
        patch_av_open(av)
        with pytest.raises(TypeError, match="something else"):
            av.open("a.wav", metadata_errors="ignore")


def test_the_mean_confidence_is_held_to_zero_to_one():
    assert whisper_server.mean_confidence([]) is None
    assert whisper_server.mean_confidence([0.5]) == 1.0
    assert whisper_server.mean_confidence([-0.1, -0.3]) == 0.823
