"""Segments and words as the reply's rows, and their confidence."""

from __future__ import annotations

import types

from omnia_infer.engines.stt.worker.transcript_rows import (
    RecognisedSegment,
    RecognisedWord,
    TranscriptRows,
)


def test_the_mean_confidence_is_held_to_zero_to_one():
    assert TranscriptRows.mean_confidence([]) is None
    assert TranscriptRows.mean_confidence([0.5]) == 1.0
    assert TranscriptRows.mean_confidence([-0.1, -0.3]) == 0.823


def test_a_word_row_is_trimmed_rounded_and_held_to_zero_to_one():
    word = types.SimpleNamespace(word=" B.", start=0.104, end=0.5049, probability=1.2)
    assert TranscriptRows.word(word) == {"word": "B.", "start": 0.1, "end": 0.5,
                                         "probability": 1.0}


class TestRecognisedSegmentFromDict:
    def test_openai_whisper_s_dict_becomes_a_segment_with_its_words(self):
        row = {"id": 3, "seek": 300, "start": 0.0, "end": 1.5, "text": " Hello there.",
               "tokens": [50364, 2425], "temperature": 0.2, "avg_logprob": -0.25,
               "compression_ratio": 0.9, "no_speech_prob": 0.01,
               "words": [{"word": " Hello", "start": 0.0, "end": 0.6, "probability": 0.9}]}

        segment = RecognisedSegment.from_dict(row)

        assert segment == RecognisedSegment(
            id=3, seek=300, start=0.0, end=1.5, text=" Hello there.", tokens=(50364, 2425),
            temperature=0.2, avg_logprob=-0.25, compression_ratio=0.9, no_speech_prob=0.01,
            words=(RecognisedWord(" Hello", 0.0, 0.6, 0.9),))

    def test_missing_optional_keys_default_to_empty(self):
        segment = RecognisedSegment.from_dict(
            {"start": 1.0, "end": 2.0, "text": "x", "avg_logprob": -0.5, "words": None})

        assert (segment.id, segment.seek, segment.tokens, segment.temperature,
                segment.compression_ratio, segment.no_speech_prob, segment.words) == (
            0, 0, (), 0.0, 0.0, 0.0, ())

    def test_its_rows_are_the_same_as_a_faster_whisper_segment_s(self):
        fields = {"id": 0, "seek": 0, "start": 0.0, "end": 1.0, "text": " Hi", "tokens": [1],
                  "temperature": 0.0, "avg_logprob": -0.2, "compression_ratio": 1.1,
                  "no_speech_prob": 0.05}
        attributes = types.SimpleNamespace(**fields, words=None)

        assert TranscriptRows.segment(0, RecognisedSegment.from_dict(fields)) == \
            TranscriptRows.segment(0, attributes)
