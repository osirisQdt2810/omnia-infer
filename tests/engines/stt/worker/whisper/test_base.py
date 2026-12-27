"""``WhisperRecogniser``: the same transcript from faster-whisper (its ``Segment`` objects) and from
mlx-whisper (openai-whisper's dicts) gives the same reply (D16), and a candidate is scored in the
language the clip is in."""

from __future__ import annotations

import dataclasses
import math
import sys
import types
from typing import Optional

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.stt.backends.faster_whisper.worker import FasterWhisperRecogniser
from omnia_infer.engines.stt.backends.mlx_whisper.worker import MlxWhisperRecogniser
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.base import Recognition
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedSegment, RecognisedWord
from omnia_infer.engines.stt.worker.transcription import ScoringRequest, Transcriber
from omnia_infer.engines.stt.worker.whisper.base import WhisperRecogniser
from tests.engines.stt.recognisers import made

SECONDS = 4
WORDS = [[(" The", 0.0, 0.4, 0.98), (" capital", 0.4, 1.1, 0.91)], [(" Paris.", 2.0, 2.9, 0.87)]]
SEGMENTS = [
    {"id": 0, "seek": 0, "start": 0.0, "end": 1.1, "text": " The capital",
     "tokens": [50364, 440, 4238], "temperature": 0.0, "avg_logprob": -0.21,
     "compression_ratio": 0.83, "no_speech_prob": 0.012},
    {"id": 1, "seek": 0, "start": 2.0, "end": 2.9, "text": " Paris.",
     "tokens": [50464, 8379, 13], "temperature": 0.0, "avg_logprob": -0.35,
     "compression_ratio": 0.83, "no_speech_prob": 0.012},
]


@dataclasses.dataclass
class _Word:
    """As ``faster_whisper.transcribe.Word``."""

    word: str
    start: float
    end: float
    probability: float


#: As ``faster_whisper.transcribe.Segment``: openai-whisper's names, as attributes.
_Segment = dataclasses.make_dataclass("_Segment", [*SEGMENTS[0], ("words", Optional[list])])


def _with_words(asked: bool, make) -> list:
    return [[make(*word) for word in words] if asked else None for words in WORDS]


def _faster_whisper(_monkeypatch) -> FasterWhisperRecogniser:
    class _Model:
        def transcribe(self, samples, *, word_timestamps, **_options):
            rows = zip(SEGMENTS, _with_words(word_timestamps, _Word), strict=True)
            return (_Segment(**row, words=words) for row, words in rows), \
                types.SimpleNamespace(language="en")

    recogniser = made(FasterWhisperRecogniser, model_id="whisper-medium")
    recogniser._model = _Model()
    return recogniser


def _mlx_whisper(monkeypatch) -> MlxWhisperRecogniser:
    def transcribe(audio, *, word_timestamps, **_options):
        rows = zip(SEGMENTS, _with_words(word_timestamps, lambda *w: vars(_Word(*w))), strict=True)
        return {"segments": [{**row, **({"words": words} if words else {})}
                             for row, words in rows], "language": "en"}

    monkeypatch.setitem(sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=transcribe))
    return made(MlxWhisperRecogniser, model_id="whisper-medium")


@pytest.mark.parametrize("response_format", ["json", "text", "verbose_json"])
@pytest.mark.parametrize("words", [False, True])
def test_both_engines_give_the_same_reply(monkeypatch, response_format, words):
    form = MultipartForm({"response_format": [response_format],
                          **({"timestamp_granularities[]": ["word"]} if words else {})},
                         {"file": b"\0" * (SECONDS * SAMPLE_RATE)})
    replies = []
    for engine in (_faster_whisper, _mlx_whisper):
        recogniser = engine(monkeypatch)
        monkeypatch.setattr(recogniser, "decode", lambda audio: [0.0] * len(audio))
        replies.append(Transcriber(recogniser).transcribe(form))

    assert replies[0] == replies[1]
    if response_format == "verbose_json":
        assert ("words" in replies[0]) is words and replies[0]["segments"][1]["id"] == 1
        assert replies[0]["duration"] == SECONDS


def test_a_segment_is_read_as_openai_whisper_names_its_parts():
    row = {"id": 3, "seek": 300, "start": 0.0, "end": 1.5, "text": " Hello there.",
           "tokens": [50364, 2425], "temperature": 0.2, "avg_logprob": -0.25,
           "compression_ratio": 0.9, "no_speech_prob": 0.01,
           "words": [{"word": " Hello", "start": 0.0, "end": 0.6, "probability": 0.9}]}
    assert WhisperRecogniser.segment(row) == RecognisedSegment(
        0.0, 1.5, " Hello there.", (RecognisedWord(" Hello", 0.0, 0.6, 0.9),), avg_logprob=-0.25,
        seek=300, tokens=(50364, 2425), temperature=0.2, compression_ratio=0.9,
        no_speech_prob=0.01)


def test_the_parts_it_may_leave_out_are_empty():
    assert WhisperRecogniser.segment({"start": 1.0, "end": 2.0, "text": "x", "avg_logprob": -0.5,
                                      "words": None, "temperature": None}) == \
        RecognisedSegment(1.0, 2.0, "x", avg_logprob=-0.5)


class _Scorer(WhisperRecogniser):
    """Hears French, and is half sure of every letter."""

    multilingual = True

    def load(self) -> None: ...

    def recognise(self, samples, request) -> Recognition: ...

    def encode(self, samples):
        self.asked = [("encode", samples)]
        return "clip"

    def detect(self, clip):
        self.asked.append(("detect", clip))
        return "fr"

    def probabilities(self, clip, language, text):
        self.asked.append((clip, language, text))
        return [0.5] * len(text)


def test_the_clip_is_encoded_once_and_each_candidate_written_after_a_space():
    scorer = made(_Scorer)
    scores = scorer.score("samples", ScoringRequest(("ab", "abc"), "en"))
    assert scorer.asked == [("encode", "samples"), ("clip", "en", " ab"), ("clip", "en", " abc")]
    assert scores.language == "en" and not scores.more
    assert [(s.text, s.logprob, s.tokens) for s in scores.rows] == [
        ("ab", round(math.log(0.5), 4), 3), ("abc", round(math.log(0.5), 4), 4)]


def test_the_language_is_the_one_heard_where_none_is_asked_for():
    scorer = made(_Scorer)
    assert scorer.score("samples", ScoringRequest(("a",), None)).language == "fr"
    scorer.multilingual = False
    assert scorer.score("samples", ScoringRequest(("a",), None)).language == "en"
    assert ("detect", "clip") not in scorer.asked
