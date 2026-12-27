"""Segments and words as the reply's rows, and their confidence."""

from __future__ import annotations

from omnia_infer.engines.stt.worker.base import Recognition
from omnia_infer.engines.stt.worker.transcript_rows import (
    RecognisedSegment,
    RecognisedWord,
    TranscriptRows,
)
from omnia_infer.engines.stt.worker.transcription import ReplyRequest


def test_the_mean_confidence_is_held_to_zero_to_one():
    assert TranscriptRows.mean_confidence([]) is None
    assert TranscriptRows.mean_confidence([0.5]) == 1.0
    assert TranscriptRows.mean_confidence([-0.1, -0.3]) == 0.823


def test_a_word_row_is_trimmed_rounded_and_held_to_zero_to_one():
    assert TranscriptRows.word(RecognisedWord(" B.", 0.104, 0.5049, 1.2)) == {
        "word": "B.", "start": 0.1, "end": 0.5, "probability": 1.0}


def test_what_an_engine_does_not_know_of_a_segment_has_its_place_all_the_same():
    assert TranscriptRows.segment(2, RecognisedSegment(0.5, 1.504, " Hi")) == {
        "id": 2, "seek": 0, "start": 0.5, "end": 1.5, "text": "Hi", "tokens": [],
        "temperature": 0.0, "avg_logprob": None, "compression_ratio": 0.0, "no_speech_prob": 0.0,
        "confidence": None}


def test_the_language_is_the_one_heard_else_the_one_asked_for():
    wanted = ReplyRequest("json", language="en", seconds=1.234)
    heard = TranscriptRows.reply("m", Recognition((), "vi"), wanted)
    silent = TranscriptRows.reply("m", Recognition(), wanted)
    assert (heard["language"], silent["language"], silent["text"]) == ("vi", "en", "")
    assert silent["duration"] == 1.23


def test_the_text_is_what_every_segment_says():
    found = Recognition((RecognisedSegment(0, 1, " One."), RecognisedSegment(1, 2, " "),
                         RecognisedSegment(2, 3, "Two. ")))
    assert found.text == "One. Two."
    assert TranscriptRows.reply("m", found, ReplyRequest("text")) == "One. Two."
