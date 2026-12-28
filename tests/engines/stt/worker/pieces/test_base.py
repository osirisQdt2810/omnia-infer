"""``PieceRecogniser``: a segment a piece, its words joined from their tokens."""

from __future__ import annotations

import math

import pytest

from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.pieces.base import HeardPiece, HeardToken, PieceRecogniser
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest
from tests.engines.stt.recognisers import made

numpy = pytest.importorskip("numpy")


class _Clips(PieceRecogniser):
    """Takes ten seconds at once; what it hears is what the test says."""

    piece_seconds = 10.0

    def load(self) -> None: ...

    def hear(self, piece) -> HeardPiece:
        self.pieces.append(len(piece))
        return self.answers.pop(0) if self.answers else HeardPiece("")


def _heard(*answers, seconds: float = 1.0):
    recogniser = made(_Clips)
    recogniser.pieces, recogniser.answers = [], list(answers)
    found = recogniser.recognise(numpy.ones(int(seconds * SAMPLE_RATE), numpy.float32),
                                 RecognitionRequest())
    return recogniser, found.segments


def test_tokens_join_into_words_with_their_times_and_how_sure_it_is():
    _, (segment,) = _heard(HeardPiece("Serve it.", (
        HeardToken(" S", 0.0, 0.08, math.log(0.9)), HeardToken("erve", 0.08, 0.24, math.log(0.8)),
        HeardToken(" it", 0.32, 0.4, 0.0), HeardToken(".", 0.4, 0.48, 0.0))))
    assert (segment.start, segment.end, segment.text) == (0.0, 0.48, "Serve it.")
    assert [(w.word, w.start, w.end) for w in segment.words] == [(" Serve", 0.0, 0.24),
                                                                  (" it.", 0.32, 0.48)]
    assert segment.words[0].probability == pytest.approx(math.sqrt(0.72))
    assert segment.avg_logprob == pytest.approx(math.log(0.72) / 4)


def test_a_model_that_says_no_times_has_a_segment_of_the_whole_piece_and_no_words():
    _, (segment,) = _heard(HeardPiece("Surf"), seconds=0.5)
    assert (segment.start, segment.end, segment.words, segment.avg_logprob) == (0.0, 0.5, (), None)


def test_a_model_that_does_not_say_how_sure_it_is():
    _, (segment,) = _heard(HeardPiece("Surf", (HeardToken("Surf", 0.1, 0.4),)))
    assert segment.avg_logprob is None and segment.words[0].probability == 1.0


def test_a_long_recording_is_heard_in_pieces_and_one_with_nothing_in_it_is_no_segment():
    said = HeardPiece("Two.", (HeardToken("Two.", 0.5, 1.0, -0.1),))
    recogniser, (segment,) = _heard(HeardPiece(""), said, seconds=25)
    assert len(recogniser.pieces) == 3 and sum(recogniser.pieces) == SAMPLE_RATE * 25
    offset = recogniser.pieces[0] / SAMPLE_RATE
    assert (segment.start, segment.end) == (offset + 0.5, offset + 1.0)
