"""How well a phoneme sequence fits a clip, under a CTC phoneme model with no language model
(1.4, D49).

    PhonemeTokens  a G2P's phonemes (``ˈɑː``, ``tʃ``) as the model's vocabulary ids: stress and
                   tie marks dropped, a symbol the vocabulary lacks split into the longest ones
                   it has, anything left unknown dropped
    CtcAlignment   the forced-alignment log-likelihood of an id sequence over a clip's per-frame
                   log probabilities: the CTC forward sum over every alignment

numpy is imported inside the methods only (the worker's venv has it; a test of the mapping
needs none).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

#: Marks a G2P writes that are not sounds: primary and secondary stress, tie bars, linking.
NOT_SOUNDS = str.maketrans("", "", "ˈˌ'͜͡‿")


class PhonemeTokens:
    """Maps phonemes to a CTC model's vocabulary (``symbol -> id``), never to its special
    tokens (``skip``)."""

    def __init__(self, vocab: Mapping[str, int], skip: Sequence[str] = ()) -> None:
        self._ids = {symbol: int(i) for symbol, i in vocab.items() if symbol not in set(skip)}
        self._longest = max((len(symbol) for symbol in self._ids), default=1)

    def symbols(self, phonemes: Sequence[str]) -> tuple[str, ...]:
        """``phonemes`` as vocabulary symbols, in order (``ˈaʊ`` -> ``aʊ``; a symbol the
        vocabulary lacks is split greedily, longest piece first; a character no piece holds is
        dropped)."""
        out: list[str] = []
        for phoneme in phonemes:
            symbol = phoneme.translate(NOT_SOUNDS).strip()
            if symbol in self._ids:
                out.append(symbol)
                continue
            at = 0
            while at < len(symbol):
                for size in range(min(self._longest, len(symbol) - at), 0, -1):
                    piece = symbol[at:at + size]
                    if piece in self._ids:
                        out.append(piece)
                        at += size
                        break
                else:
                    at += 1
        return tuple(out)

    def ids(self, symbols: Sequence[str]) -> list[int]:
        """The vocabulary ids of :meth:`symbols`' output."""
        return [self._ids[symbol] for symbol in symbols]


class CtcAlignment:
    """The CTC forward algorithm in log space, blank id ``blank``."""

    def __init__(self, blank: int) -> None:
        self.blank = blank

    def log_likelihood(self, log_probs: Any, targets: Sequence[int]) -> float:
        """``log P(targets | clip)``: the log of the summed probability of every frame-level
        alignment of ``targets`` to ``log_probs`` (frames x vocabulary, each row a log
        distribution), blanks between and around, a repeated id kept apart by a blank;
        ``-inf`` when the clip has too few frames for them."""
        import numpy

        frames = numpy.asarray(log_probs, dtype=numpy.float64)
        if not len(targets) or not len(frames):
            return -math.inf
        extended = numpy.full(2 * len(targets) + 1, self.blank, dtype=numpy.int64)
        extended[1::2] = targets
        size = len(extended)
        # A label may skip the blank before it when it differs from the label two back.
        skip = numpy.zeros(size, dtype=bool)
        skip[3::2] = extended[3::2] != extended[1:-2:2]
        alpha = numpy.full(size, -numpy.inf)
        alpha[0] = frames[0, self.blank]
        alpha[1] = frames[0, extended[1]]
        for row in frames[1:]:
            stay = alpha
            step = numpy.concatenate(([-numpy.inf], alpha[:-1]))
            jump = numpy.where(skip, numpy.concatenate(([-numpy.inf] * 2, alpha[:-2])),
                               -numpy.inf)
            alpha = numpy.logaddexp(numpy.logaddexp(stay, step), jump) + row[extended]
        return float(numpy.logaddexp(alpha[-1], alpha[-2]))
