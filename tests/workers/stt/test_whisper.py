"""``WhisperWorker`` over an injected recogniser, faster-whisper's recogniser, and faster-whisper's
``av.open(..., metadata_errors=...)`` on a PyAV that dropped the keyword."""

from __future__ import annotations

import types

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.workers.stt import (
    FasterWhisperRecogniser,
    PyAvCompat,
    RecognisedInfo,
    RecognisedSegment,
    RecognisedWord,
    RecognitionRequest,
    RequestError,
    WhisperWorker,
)
from omnia_infer.workers.stt.whisper import SAMPLE_RATE


class TestPyAvCompat:
    def test_metadata_errors_is_dropped_only_when_pyav_refuses_it(self):
        calls = []

        def strict_open(*args, **kwargs):
            calls.append(kwargs)
            if "metadata_errors" in kwargs:
                raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
            return "container"

        av = types.SimpleNamespace(open=strict_open)
        PyAvCompat.patch(av)
        PyAvCompat.patch(av)  # idempotent
        assert av.open("a.wav", metadata_errors="ignore") == "container"
        assert calls == [{"metadata_errors": "ignore"}, {}]

    def test_another_type_error_propagates(self):
        def broken(*args, **kwargs):
            raise TypeError("something else")

        av = types.SimpleNamespace(open=broken)
        PyAvCompat.patch(av)
        with pytest.raises(TypeError, match="something else"):
            av.open("a.wav", metadata_errors="ignore")


class _FakeRecogniser:
    """Decodes ``audio`` to ``len(audio)`` samples and records each request."""

    def __init__(self, *, undecodable: bool = False) -> None:
        self.loaded = False
        self.requests: list[RecognitionRequest] = []
        self.undecodable = undecodable

    def load(self) -> None:
        self.loaded = True

    def describe(self) -> str:
        return "fake"

    def decode(self, audio: bytes) -> list[float]:
        if self.undecodable:
            raise RequestError("the file is not audio this server can decode: junk")
        return [0.0] * len(audio)

    def recognise(self, samples, request):
        self.requests.append(request)
        segment = RecognisedSegment(id=0, seek=0, start=0.0, end=1.0, text=" Hello.",
                                    tokens=(1, 2), temperature=0.0, avg_logprob=-0.1,
                                    compression_ratio=1.0, no_speech_prob=0.0,
                                    words=(RecognisedWord(" Hello.", 0.0, 1.0, 0.9),))
        return [segment], RecognisedInfo("en", len(samples) / SAMPLE_RATE)


def _form(seconds: float = 2.0, **fields: str) -> MultipartForm:
    return MultipartForm(fields={k: [v] for k, v in fields.items()},
                         files={"file": b"\0" * int(seconds * SAMPLE_RATE)})


class TestWhisperWorker:
    def test_loaded_follows_the_recogniser(self):
        worker = WhisperWorker("whisper-small", _FakeRecogniser())
        assert not worker.loaded
        worker.load()
        assert worker.loaded

    def test_an_english_only_model_forces_english(self):
        recogniser = _FakeRecogniser()
        WhisperWorker("whisper-small.en", recogniser).transcribe(_form(language="fr"))
        assert recogniser.requests[0].language == "en"

    def test_a_multilingual_model_takes_the_asked_language_or_none(self):
        recogniser = _FakeRecogniser()
        worker = WhisperWorker("whisper-small", recogniser)
        worker.transcribe(_form(language="vi"))
        worker.transcribe(_form())
        assert [r.language for r in recogniser.requests] == ["vi", None]

    @pytest.mark.parametrize(("seconds", "vad"), [(1.0, False), (1.5, True), (3.0, True)])
    def test_vad_is_on_from_one_and_a_half_seconds(self, seconds, vad):
        recogniser = _FakeRecogniser()
        WhisperWorker("whisper-small", recogniser).transcribe(_form(seconds))
        assert recogniser.requests[0].vad is vad

    def test_the_request_carries_prompt_temperature_and_words(self):
        recogniser = _FakeRecogniser()
        form = MultipartForm(fields={"prompt": ["Anki"], "temperature": ["0.4"],
                                     "timestamp_granularities[]": ["word"]},
                             files={"file": b"\0" * SAMPLE_RATE})
        WhisperWorker("whisper-small", recogniser).transcribe(form)
        assert recogniser.requests[0] == RecognitionRequest(
            language=None, initial_prompt="Anki", word_timestamps=True, temperature=0.4,
            vad=False)

    def test_a_bad_temperature_is_refused(self):
        with pytest.raises(RequestError, match="temperature"):
            WhisperWorker("whisper-small", _FakeRecogniser()).transcribe(
                _form(temperature="warm"))

    def test_an_empty_file_is_refused(self):
        form = MultipartForm(fields={}, files={"file": b""})
        with pytest.raises(RequestError, match="no audio"):
            WhisperWorker("whisper-small", _FakeRecogniser()).transcribe(form)

    def test_undecodable_audio_is_refused(self):
        with pytest.raises(RequestError, match="decode"):
            WhisperWorker("whisper-small", _FakeRecogniser(undecodable=True)).transcribe(
                _form())

    def test_the_reply_is_built_from_the_recogniser_s_segments(self):
        fmt, reply = WhisperWorker("whisper-small", _FakeRecogniser()).transcribe(
            _form(1.0, response_format="verbose_json", word_timestamps="true"))
        assert fmt == "verbose_json"
        assert (reply["text"], reply["language"], reply["model"], reply["duration"]) == (
            "Hello.", "en", "whisper-small", 1.0)
        assert reply["words"] == [{"word": "Hello.", "start": 0.0, "end": 1.0,
                                   "probability": 0.9}]


class TestFasterWhisperRecogniser:
    def test_the_request_maps_onto_faster_whisper_s_keywords(self):
        calls = []

        class _Model:
            def transcribe(self, samples, **options):
                calls.append(options)
                return iter(["segment"]), "info"

        recogniser = FasterWhisperRecogniser("/models/x", beam_size=3)
        recogniser._model = _Model()
        segments, info = recogniser.recognise([0.0], RecognitionRequest(
            language="en", initial_prompt=None, word_timestamps=True, temperature=None,
            vad=True))

        assert (segments, info) == (["segment"], "info")
        assert calls == [{"beam_size": 3, "word_timestamps": True, "language": "en",
                          "initial_prompt": None, "vad_filter": True}]
        assert recogniser.describe() == "cpu (int8)"
