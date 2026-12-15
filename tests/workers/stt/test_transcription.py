"""``SpeechWorker`` over an injected recogniser: the request it builds and the reply it gives."""

from __future__ import annotations

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.workers.stt import (
    RecognisedInfo,
    RecognisedSegment,
    RecognisedWord,
    Recognition,
    RecognitionRequest,
    RequestError,
    SpeechWorker,
)
from omnia_infer.workers.stt.transcription import SAMPLE_RATE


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
        return Recognition((segment,), RecognisedInfo("en", len(samples) / SAMPLE_RATE))


def _form(seconds: float = 2.0, **fields: str) -> MultipartForm:
    return MultipartForm(fields={k: [v] for k, v in fields.items()},
                         files={"file": b"\0" * int(seconds * SAMPLE_RATE)})


class TestSpeechWorker:
    def test_loaded_follows_the_recogniser(self):
        worker = SpeechWorker("whisper-small", _FakeRecogniser())
        assert not worker.loaded
        worker.load()
        assert worker.loaded

    def test_an_english_only_model_forces_english(self):
        recogniser = _FakeRecogniser()
        SpeechWorker("whisper-small.en", recogniser).transcribe(_form(language="fr"))
        assert recogniser.requests[0].language == "en"

    def test_a_multilingual_model_takes_the_asked_language_or_none(self):
        recogniser = _FakeRecogniser()
        worker = SpeechWorker("whisper-small", recogniser)
        worker.transcribe(_form(language="vi"))
        worker.transcribe(_form())
        assert [r.language for r in recogniser.requests] == ["vi", None]

    @pytest.mark.parametrize(("seconds", "vad"), [(1.0, False), (1.5, True), (3.0, True)])
    def test_vad_is_on_from_one_and_a_half_seconds(self, seconds, vad):
        recogniser = _FakeRecogniser()
        SpeechWorker("whisper-small", recogniser).transcribe(_form(seconds))
        assert recogniser.requests[0].vad is vad

    def test_the_request_carries_prompt_temperature_and_words(self):
        recogniser = _FakeRecogniser()
        form = MultipartForm(fields={"prompt": ["Anki"], "temperature": ["0.4"],
                                     "timestamp_granularities[]": ["word"]},
                             files={"file": b"\0" * SAMPLE_RATE})
        SpeechWorker("whisper-small", recogniser).transcribe(form)
        assert recogniser.requests[0] == RecognitionRequest(
            language=None, initial_prompt="Anki", word_timestamps=True, temperature=0.4,
            vad=False)

    def test_a_bad_temperature_is_refused(self):
        with pytest.raises(RequestError, match="temperature"):
            SpeechWorker("whisper-small", _FakeRecogniser()).transcribe(
                _form(temperature="warm"))

    def test_an_empty_file_is_refused(self):
        form = MultipartForm(fields={}, files={"file": b""})
        with pytest.raises(RequestError, match="no audio"):
            SpeechWorker("whisper-small", _FakeRecogniser()).transcribe(form)

    def test_undecodable_audio_is_refused(self):
        with pytest.raises(RequestError, match="decode"):
            SpeechWorker("whisper-small", _FakeRecogniser(undecodable=True)).transcribe(
                _form())

    def test_the_reply_is_built_from_the_recogniser_s_segments(self):
        fmt, reply = SpeechWorker("whisper-small", _FakeRecogniser()).transcribe(
            _form(1.0, response_format="verbose_json", word_timestamps="true"))
        assert fmt == "verbose_json"
        assert (reply["text"], reply["language"], reply["model"], reply["duration"]) == (
            "Hello.", "en", "whisper-small", 1.0)
        assert reply["words"] == [{"word": "Hello.", "start": 0.0, "end": 1.0,
                                   "probability": 0.9}]

    def test_a_segment_without_a_probability_gives_no_confidence(self):
        class _NoProbability(_FakeRecogniser):
            def recognise(self, samples, request):
                segment = RecognisedSegment(id=0, seek=0, start=0.0, end=1.0, text="hi",
                                            tokens=(), temperature=0.0, avg_logprob=None,
                                            compression_ratio=0.0, no_speech_prob=0.0)
                return Recognition((segment,), RecognisedInfo("en", 1.0))

        _fmt, reply = SpeechWorker("parakeet-tdt-0.6b-v2", _NoProbability()).transcribe(
            _form(1.0, response_format="verbose_json"))

        assert reply["confidence"] is None
        assert (reply["segments"][0]["avg_logprob"], reply["segments"][0]["confidence"]) == (
            None, None)
