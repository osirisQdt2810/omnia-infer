"""How well a sequence of phonemes fits a clip: the CTC sum against brute force, and a G2P's symbols
as the model's own."""

from __future__ import annotations

import math

import numpy
import pytest

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.alignment import (
    CtcAlignment,
    PhonemeTokens,
)


def _log_rows(*rows):
    """Per-frame log distributions from probability rows (each normalised)."""
    values = numpy.asarray(rows, dtype=numpy.float64)
    return numpy.log(values / values.sum(axis=1, keepdims=True))


def _brute_force(log_probs, targets, blank=0):
    """The CTC likelihood by enumerating every frame path that collapses to ``targets``."""
    import itertools

    total = 0.0
    frames, vocab = log_probs.shape
    for path in itertools.product(range(vocab), repeat=frames):
        collapsed = [t for i, t in enumerate(path) if t != blank and (i == 0 or t != path[i - 1])]
        if collapsed == list(targets):
            total += math.exp(sum(log_probs[i][t] for i, t in enumerate(path)))
    return math.log(total) if total else -math.inf


class TestCtcAlignment:
    LOG_PROBS = _log_rows([0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5], [0.6, 0.2, 0.2])

    @pytest.mark.parametrize("targets", [(1,), (2,), (1, 2), (2, 1), (1, 1), (1, 2, 1)])
    def test_it_sums_every_alignment(self, targets):
        assert CtcAlignment(0).log_likelihood(self.LOG_PROBS, targets) == pytest.approx(
            _brute_force(self.LOG_PROBS, targets))

    def test_too_few_frames_is_impossible(self):
        # "a a" needs a blank between them: three frames, and there are two.
        assert CtcAlignment(0).log_likelihood(self.LOG_PROBS[:2], (1, 1)) == -math.inf
        assert CtcAlignment(0).log_likelihood(self.LOG_PROBS, ()) == -math.inf


class TestPhonemeTokens:
    VOCAB = {"<pad>": 0, "p": 1, "aʊ": 2, "a": 3, "n": 4, "s": 5, "d": 6, "z": 7, "|": 8}

    def test_stress_and_ties_are_dropped_and_known_symbols_kept(self):
        tokens = PhonemeTokens(self.VOCAB, ("<pad>", "|"))
        assert tokens.symbols(["p", "ˈaʊ", "n", "s"]) == ("p", "aʊ", "n", "s")
        assert tokens.ids(["p", "aʊ"]) == [1, 2]

    def test_an_unknown_symbol_splits_into_the_longest_known_pieces(self):
        tokens = PhonemeTokens(self.VOCAB, ("<pad>", "|"))
        assert tokens.symbols(["dz", "aʊn", "ʔ", "|"]) == ("d", "z", "aʊ", "n")
