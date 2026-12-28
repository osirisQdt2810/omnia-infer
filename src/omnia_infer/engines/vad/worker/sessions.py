"""``ActivitySessions``: the recordings a detector is listening to (1.7, D52), one ``POST
/v1/audio/activity`` per chunk the gateway forwards.

``open`` makes the listen (its detector state and resampler) and says what a window covers
(``window_ms``) and how much more audio the resampler needs to finish one (``delay_ms``); each
``feed`` resamples its chunk, cuts it into the detector's windows and answers the probability of
every window it completed, with the first one's number. Nothing of the audio is kept beyond the
unfinished window.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Callable, ClassVar

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.vad.worker.base import DetectorState, VoiceDetector
from omnia_infer.engines.vad.worker.resampler import Resampler
from omnia_infer.engines.worker.live_sessions import LiveSession, LiveSessions


@dataclasses.dataclass
class _Listen(LiveSession):
    """One listen: its detector state, its resampler and the window being filled."""

    state: DetectorState
    resampler: Resampler
    pending: Any
    #: Windows judged so far.
    windows: int = 0


class ActivitySessions(LiveSessions[_Listen]):
    noun, max_open = "listen", 32
    when_full = f"this model already follows {max_open} recordings"
    #: As long as a recording may last: a client that says nothing for a while (a muted
    #: microphone) has not gone, and an idle listen is a few kilobytes.
    idle_seconds: ClassVar[float] = 600.0

    def __init__(self, detector: VoiceDetector, *,
                 clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(clock=clock)
        self.detector = detector

    def begin(self, form: MultipartForm) -> tuple[_Listen, dict[str, Any]]:
        import numpy

        detector, rate = self.detector, self.rate(form, self.detector.sample_rate)
        listen = _Listen(detector.listen(), Resampler(rate, detector.sample_rate),
                         numpy.zeros(0, numpy.float32))
        return listen, {"model": detector.model_id, "detector": detector.name,
                        "window_ms": detector.window_ms,
                        "delay_ms": round(listen.resampler.delay_ms, 3)}

    def feed(self, listen: _Listen, form: MultipartForm) -> dict[str, Any]:
        import numpy

        samples = numpy.frombuffer(self.chunk(form), dtype="<i2").astype(numpy.float32) / 32768.0
        heard = numpy.concatenate([listen.pending, listen.resampler.feed(samples)])
        size = self.detector.window_samples
        whole = len(heard) // size
        probabilities = [round(listen.state.probability(heard[n * size:(n + 1) * size]), 4)
                         for n in range(whole)]
        listen.pending = heard[whole * size:]
        first, listen.windows = listen.windows, listen.windows + whole
        return {"first": first, "probabilities": probabilities}
