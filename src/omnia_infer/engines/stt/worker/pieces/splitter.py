"""``SilenceSplitter``: where a long recording is cut."""

from __future__ import annotations

from typing import Any, Iterator

from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE


class SilenceSplitter:
    """Cuts a long take into pieces of at most ``max_seconds``, each cut in the quietest 20 ms
    of the last ``search_seconds`` before the limit, so a cut falls between words; a take under
    the limit is one piece. numpy only, no voice-activity model to pin."""

    #: The frame the loudness is measured on: 20 ms at 16 kHz.
    FRAME = SAMPLE_RATE // 50

    def __init__(self, max_seconds: float, search_seconds: float = 5.0) -> None:
        if max_seconds <= 0:
            raise ValueError("max_seconds must be above 0")
        self.max_samples = int(max_seconds * SAMPLE_RATE)
        self.search_samples = min(int(search_seconds * SAMPLE_RATE), self.max_samples // 2)

    def pieces(self, samples: Any) -> Iterator[tuple[int, Any]]:
        """``(offset in samples, piece)`` for each piece of ``samples``, in order."""
        import numpy

        start, total = 0, len(samples)
        while total - start > self.max_samples:
            window_start = start + self.max_samples - self.search_samples
            window = numpy.asarray(samples[window_start:start + self.max_samples])
            frames = len(window) // self.FRAME
            if frames:
                loudness = numpy.square(window[:frames * self.FRAME]).reshape(
                    frames, self.FRAME).mean(axis=1)
                # The quietest frame, the latest of equals: pieces stay as long as they may.
                quietest = frames - 1 - int(numpy.argmin(loudness[::-1]))
                cut = window_start + quietest * self.FRAME + self.FRAME // 2
            else:
                cut = start + self.max_samples
            yield start, samples[start:cut]
            start = cut
        if total > start or start == 0:
            yield start, samples[start:]
