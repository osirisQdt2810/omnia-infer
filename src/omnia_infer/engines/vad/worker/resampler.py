"""``Resampler``: one listen's audio at the model's rate, chunk by chunk, numpy only.

A microphone gives 44.1 or 48 kHz; the model reads 16. Each output sample is the input weighted
by a windowed sinc cut below the lower rate's half, so what the model cannot hear (hiss above
8 kHz) does not fold back onto a voice. The input is kept from chunk to chunk, so the cut
between two chunks is never heard; an output sample waits for the input just after it
(:attr:`Resampler.delay_ms`, about a millisecond). The first output sample stands on the first
input sample: window times stay the recording's own.
"""

from __future__ import annotations

import math
from typing import Any

#: Zero crossings of the sinc on each side, and the share of the band it keeps.
_CROSSINGS = 8
_ROLLOFF = 0.92


class Resampler:
    """16-bit or float mono at ``source`` Hz -> float32 at ``target`` Hz (see the module
    docstring)."""

    def __init__(self, source: int, target: int) -> None:
        import numpy

        self.source, self.target = source, target
        self._step = source / target
        #: The filter's half-width, in input samples.
        self._half = 0.0 if source == target else _CROSSINGS * max(1.0, self._step) / _ROLLOFF
        self._reach = int(self._half) + 1
        # Silence before the first sample, so the first output has both its sides.
        self._kept = numpy.zeros(self._reach, numpy.float32)
        #: The input position of ``_kept[0]``, and the next output sample's number.
        self._start = -self._reach
        self._next = 0

    @property
    def delay_ms(self) -> float:
        """How much input after an output sample it waits for."""
        return 0.0 if self.source == self.target else 1000.0 * (self._reach + 1) / self.source

    def feed(self, samples: Any) -> Any:
        """Every output sample ``samples`` (float32, right after the last ones) completes."""
        import numpy

        if self.source == self.target:
            return samples
        self._kept = numpy.concatenate([self._kept, samples])
        # The last output whose right side has arrived.
        ready = math.floor((self._start + len(self._kept) - 1 - self._reach) / self._step) + 1
        if ready <= self._next:
            return numpy.zeros(0, numpy.float32)
        at = numpy.arange(self._next, ready) * self._step
        base = numpy.floor(at).astype(numpy.int64)
        offsets = numpy.arange(-self._reach + 1, self._reach + 1)
        distance = at[:, None] - (base[:, None] + offsets)
        cut = _ROLLOFF * min(1.0, 1.0 / self._step)
        weights = cut * numpy.sinc(cut * distance) * numpy.where(
            numpy.abs(distance) < self._half,
            0.5 + 0.5 * numpy.cos(numpy.pi * distance / self._half), 0.0)
        out = (self._kept[base[:, None] + offsets - self._start] * weights).sum(axis=1)
        self._next = ready
        keep_from = int(self._next * self._step) - self._reach
        drop = keep_from - self._start
        if drop > 0:
            self._kept, self._start = self._kept[drop:], keep_from
        return out.astype(numpy.float32)
