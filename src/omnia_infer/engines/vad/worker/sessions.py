"""The worker's open listens (1.7, D52): ``POST /v1/audio/activity``, one call per chunk the
gateway forwards, each naming its session.

    ActivitySessions  the open listens, by id: ``open``, ``feed`` and ``cancel`` calls, each a
                      multipart form (``session``, ``op``, ``sample_rate``, and for ``feed`` the
                      ``file``: 16-bit little-endian mono PCM)
    RequestError      a call this worker refuses

``open`` makes the listen (its detector state and resampler) and says what a window covers
(``window_ms``) and how much more audio the resampler needs to finish one (``delay_ms``); each
``feed`` resamples its chunk, cuts it into the detector's windows and answers the probability of
every window it completed, with the first one's number; ``cancel`` closes it. A listen nobody has
fed for :data:`IDLE_SECONDS` (a gateway gone) is closed by the next call. Nothing of the audio is
kept beyond the unfinished window.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from typing import Any, Callable

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.vad.worker.detector import DetectorState, VoiceDetector
from omnia_infer.engines.vad.worker.resampler import Resampler

#: A listen no call has reached for this long is closed by the next call (seconds).
IDLE_SECONDS = 60.0
#: The most listens one worker holds at once.
MAX_SESSIONS = 32
#: The rates a client may send (Hz).
MIN_RATE, MAX_RATE = 8000, 96000
OPS = ("open", "feed", "cancel")


class RequestError(ValueError):
    """A call this worker refuses (an unknown op or session, a bad rate, too many listens)."""


@dataclasses.dataclass
class _Listen:
    """One open listen: its detector state, its resampler and the window being filled."""

    state: DetectorState
    resampler: Resampler
    touched: float
    pending: Any
    #: Windows judged so far.
    windows: int = 0
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)


class ActivitySessions:
    """The worker's open listens (see the module docstring)."""

    def __init__(self, model_id: str, detector: VoiceDetector, *,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.model_id = model_id
        self.detector = detector
        self.clock = clock
        self._listens: dict[str, _Listen] = {}
        self._lock = threading.Lock()

    @property
    def open_count(self) -> int:
        return len(self._listens)

    def handle(self, form: MultipartForm) -> dict[str, Any]:
        """The reply to one call.

        Raises:
            RequestError: an unknown op or session, a bad rate, odd bytes or too many listens.
        """
        op = form.get("op") or "feed"
        session_id = form.get("session").strip()
        if op not in OPS:
            raise RequestError(f"op must be one of {', '.join(OPS)}, not {op!r}")
        if not session_id or len(session_id) > 64:
            raise RequestError("a call names its session (1 to 64 characters)")
        with self._lock:
            self._expire()
            if op == "open":
                return self._open(session_id, form)
            listen = self._listens.get(session_id)
            if listen is None:
                raise RequestError(f"no open listen {session_id!r} (it ended, or this model "
                                   "restarted)")
            if op == "cancel":
                del self._listens[session_id]
                return {"session": session_id, "closed": True}
            listen.touched = self.clock()
        with listen.lock:  # one chunk of a listen at a time; listens do not wait for each other
            return self._feed(session_id, listen, form.files.get("file", b""))

    def _open(self, session_id: str, form: MultipartForm) -> dict[str, Any]:
        import numpy

        if session_id in self._listens:
            raise RequestError(f"the listen {session_id!r} is already open")
        if len(self._listens) >= MAX_SESSIONS:
            raise RequestError(f"this model already follows {MAX_SESSIONS} recordings")
        try:
            rate = int(form.get("sample_rate") or self.detector.sample_rate)
        except ValueError:
            raise RequestError("sample_rate must be a whole number of Hz") from None
        if not MIN_RATE <= rate <= MAX_RATE:
            raise RequestError(f"sample_rate must be {MIN_RATE} to {MAX_RATE} Hz")
        self._listens[session_id] = _Listen(
            self.detector.listen(), Resampler(rate, self.detector.sample_rate), self.clock(),
            numpy.zeros(0, numpy.float32))
        return {"session": session_id, "model": self.model_id, "detector": self.detector.name,
                "window_ms": self.detector.window_ms,
                "delay_ms": round(self._listens[session_id].resampler.delay_ms, 3)}

    def _feed(self, session_id: str, listen: _Listen, pcm: bytes) -> dict[str, Any]:
        import numpy

        if len(pcm) % 2:
            raise RequestError("the audio is 16-bit PCM: an even number of bytes")
        samples = numpy.frombuffer(pcm, dtype="<i2").astype(numpy.float32) / 32768.0
        heard = numpy.concatenate([listen.pending, listen.resampler.feed(samples)])
        size = self.detector.window_samples
        whole = len(heard) // size
        probabilities = [round(listen.state.probability(heard[n * size:(n + 1) * size]), 4)
                         for n in range(whole)]
        listen.pending = heard[whole * size:]
        first, listen.windows = listen.windows, listen.windows + whole
        return {"session": session_id, "first": first, "probabilities": probabilities}

    def _expire(self) -> None:
        now = self.clock()
        for session_id in [k for k, listen in self._listens.items()
                           if now - listen.touched > IDLE_SECONDS]:
            del self._listens[session_id]
