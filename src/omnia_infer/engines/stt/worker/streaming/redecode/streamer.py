"""``RedecodeStreamer``: the generic live decoder, the recogniser's offline pass over all the
audio so far (1.5, D50).

Any recogniser streams this way: each time at least ``interval`` seconds of new audio have
arrived, the whole utterance is decoded again and its text becomes the hypothesis. Nothing is
carried between passes but the audio, so it is exact but its cost grows with the utterance:
a spoken question of a few seconds costs a few passes of a few seconds each.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.streaming.base import Streamer
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest

if TYPE_CHECKING:
    from omnia_infer.engines.stt.worker.base import Recogniser


class RedecodeStreamer(Streamer):
    """Decodes everything heard so far again, at most once per ``interval`` seconds of new
    audio, in ``language`` (None: the model detects it)."""

    def __init__(self, recogniser: "Recogniser", *, interval: float = 0.25,
                 language: "str | None" = None) -> None:
        super().__init__(recogniser)
        self.interval = interval
        self.language = language
        self._chunks: list[Any] = []
        self._samples = 0
        self._decoded_at = 0
        self._last = ""

    def feed(self, samples: Any) -> str:
        import numpy

        if len(samples):
            self._chunks.append(numpy.asarray(samples, dtype=numpy.float32))
            self._samples += len(samples)
        if self._samples - self._decoded_at < self.interval * SAMPLE_RATE:
            return self._last
        audio = numpy.concatenate(self._chunks) if self._chunks else numpy.zeros(0, "float32")
        self._chunks = [audio]
        self._decoded_at = self._samples
        recognition = self.recogniser.recognise(audio, RecognitionRequest(
            language=self.language, initial_prompt=None, word_timestamps=False,
            temperature=0.0, vad=False))
        self._last = " ".join(t for t in (str(s.text).strip() for s in recognition.segments)
                              if t)
        return self._last

    def close(self) -> None:
        self._chunks = []
