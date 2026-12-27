"""A recogniser's live transcriptions (1.5, D50): ``POST /v1/audio/stream``, one call per chunk the
gateway forwards, each naming its session.

    StreamSessions  the open sessions, by id: ``open``, ``feed``, ``finish`` and ``cancel``
                    calls, each a multipart form (``session``, ``op``, ``sample_rate``,
                    ``language``, and for ``feed`` the ``file``: 16-bit little-endian mono
                    PCM)

``open`` makes the session (the model has loaded by then: the gateway waited for it); each
``feed`` resamples its chunk to 16 kHz, keeps it, and answers the text heard so far, the seconds
of audio received, and ``speech_end``: where the voice was last heard (the end of the last 20 ms
frame at least :data:`VOICED_SHARE` of the loudest one so far, and above :data:`VOICED_FLOOR`),
which the gateway's endpoint reads; ``finish`` decodes the whole utterance again with the
recogniser's full context (the final pass) and closes the session; ``cancel`` closes it. A
session nobody has fed for :data:`IDLE_SECONDS` (a gateway gone) is closed by the next call. The
worker answers one call at a time (its recogniser's lock), so sessions take turns.
"""

from __future__ import annotations

import dataclasses
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.streaming.base import Streamer
from omnia_infer.engines.stt.worker.streaming.redecode.streamer import RedecodeStreamer
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest
from omnia_infer.engines.worker.server import RequestError

if TYPE_CHECKING:
    from omnia_infer.engines.stt.worker.transcription import Transcriber

#: A session no call has reached for this long is closed by the next call (seconds).
IDLE_SECONDS = 60.0
#: The most sessions one worker holds at once.
MAX_SESSIONS = 8
#: The longest utterance a session takes (seconds of audio); a feed beyond it is refused.
MAX_SECONDS = 120.0
#: The rates a client may send (Hz).
MIN_RATE, MAX_RATE = 8000, 96000
#: A 20 ms frame is voice when its RMS is at least this share of the loudest frame so far
#: (-20 dB) ...
VOICED_SHARE = 0.1
#: ... and above this RMS (about -50 dBFS): a room's hiss is never voice.
VOICED_FLOOR = 0.003
#: The frame the voice is measured on (samples at 16 kHz).
FRAME = SAMPLE_RATE // 50
OPS = ("open", "feed", "finish", "cancel")


@dataclasses.dataclass
class _Session:
    """One open utterance: its streamer, its audio at 16 kHz, and its resampler."""

    streamer: Streamer
    language: Optional[str]
    sample_rate: int
    resampler: Any
    touched: float
    chunks: list = dataclasses.field(default_factory=list)
    samples: int = 0
    #: The loudest frame's RMS so far, and where the voice was last heard (samples).
    peak: float = 0.0
    voiced_until: int = 0

    def measure(self, samples: Any) -> None:
        """Follow the voice through ``samples``, the audio right after what was measured."""
        import numpy

        frames = len(samples) // FRAME
        if not frames:
            return
        rms = numpy.sqrt(numpy.square(samples[:frames * FRAME].reshape(frames, FRAME))
                         .mean(axis=1))
        self.peak = max(self.peak, float(rms.max()))
        voiced = numpy.nonzero(rms >= max(VOICED_SHARE * self.peak, VOICED_FLOOR))[0]
        if len(voiced):
            self.voiced_until = self.samples + (int(voiced[-1]) + 1) * FRAME


class StreamSessions:
    """The recogniser's open live transcriptions (see the module docstring)."""

    def __init__(self, transcriber: "Transcriber", choice: str = "auto", *,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.recogniser = transcriber.recogniser
        #: What decodes takes it: these sessions, and the other requests of the same model.
        self.decoding = transcriber.lock
        self.choice = choice
        self.clock = clock
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    def handle(self, form: MultipartForm) -> dict[str, Any]:
        """The reply to one call.

        Raises:
            RequestError: an unknown op or session, a bad rate, too many sessions, an
                utterance past :data:`MAX_SECONDS`, or a model that hears sounds.
        """
        op = form.get("op") or "feed"
        session_id = form.get("session").strip()
        if op not in OPS:
            raise RequestError(f"op must be one of {', '.join(OPS)}, not {op!r}")
        if not session_id or len(session_id) > 64:
            raise RequestError("a stream call names its session (1 to 64 characters)")
        with self._lock:
            self._expire()
            if op == "open":
                return self._open(session_id, form)
            session = self._sessions.get(session_id)
            if session is None:
                raise RequestError(f"no open stream {session_id!r} (it ended, or this model "
                                   "restarted)")
            session.touched = self.clock()
            if op == "cancel":
                self._close(session_id)
                return {"session": session_id, "closed": True}
            heard = self._feed(session, form.files.get("file", b""))
            if op == "finish":
                return self._finish(session_id, session)
            return {"session": session_id, "text": heard,
                    "speech_end": round(session.voiced_until / SAMPLE_RATE, 3),
                    "audio_seconds": round(session.samples / SAMPLE_RATE, 3)}

    @property
    def open_count(self) -> int:
        return len(self._sessions)

    def _open(self, session_id: str, form: MultipartForm) -> dict[str, Any]:
        if self.recogniser.hears != "words":
            raise RequestError(f"the model {self.recogniser.model_id!r} hears "
                               f"{self.recogniser.hears}, not words: it cannot transcribe live")
        if session_id in self._sessions:
            raise RequestError(f"the stream {session_id!r} is already open")
        if len(self._sessions) >= MAX_SESSIONS:
            raise RequestError(f"this model already holds {MAX_SESSIONS} live transcriptions")
        try:
            rate = int(form.get("sample_rate") or SAMPLE_RATE)
        except ValueError:
            raise RequestError("sample_rate must be a whole number of Hz") from None
        if not MIN_RATE <= rate <= MAX_RATE:
            raise RequestError(f"sample_rate must be {MIN_RATE} to {MAX_RATE} Hz")
        language = self.recogniser.language_for(form.get("language"))
        with self.decoding:
            streamer = self._streamer(language)
        self._sessions[session_id] = _Session(streamer, language, rate, self._resampler(rate),
                                              self.clock())
        return {"session": session_id, "streamer": type(streamer).__name__,
                "audio_seconds": 0.0}

    def _streamer(self, language: Optional[str]) -> Streamer:
        """A decoder for one utterance: "native", the recogniser's own (where there is none, the
        model's log says so); "redecode", the generic one; "auto", the one its bench measured
        faster at the same quality."""
        wanted = self.recogniser.auto_streamer if self.choice == "auto" else self.choice
        own = None if wanted == "redecode" else self.recogniser.native_streamer(language)
        if own is not None:
            return own
        if self.choice == "native":
            print(f"[{self.recogniser.model_id}] has no native streamer; streaming by decoding "
                  "again", file=sys.stderr, flush=True)
        return RedecodeStreamer(self.recogniser, language=language)

    def _feed(self, session: _Session, pcm: bytes) -> str:
        """``pcm`` resampled, measured, kept, and fed; the text heard so far."""
        samples = self._samples(session, pcm)
        if session.samples + len(samples) > MAX_SECONDS * SAMPLE_RATE:
            raise RequestError(f"a live transcription takes at most {MAX_SECONDS:.0f} s of "
                               "audio")
        if len(samples):
            session.measure(samples)
            session.chunks.append(samples)
            session.samples += len(samples)
        with self.decoding:
            return session.streamer.feed(samples)

    def _finish(self, session_id: str, session: _Session) -> dict[str, Any]:
        """The final pass: the whole utterance, decoded again with the full context."""
        import numpy

        audio = (numpy.concatenate(session.chunks) if session.chunks
                 else numpy.zeros(0, dtype=numpy.float32))
        seconds = len(audio) / SAMPLE_RATE
        self._close(session_id)
        text, language = "", session.language or ""
        if len(audio):
            with self.decoding:
                recognition = self.recogniser.recognise(audio, RecognitionRequest(
                    language=session.language, initial_prompt=None, word_timestamps=False,
                    temperature=0.0, vad=seconds >= 1.5))
            text = " ".join(t for t in (str(s.text).strip() for s in recognition.segments) if t)
            language = getattr(recognition.info, "language", "") or language
        return {"session": session_id, "text": text, "language": language,
                "model": self.recogniser.model_id, "audio_seconds": round(seconds, 3)}

    def _close(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is not None:
            try:
                session.streamer.close()
            except Exception as exc:  # noqa: BLE001 - a session's own cleanup, logged
                print(f"[{self.recogniser.model_id}] closing a stream failed: {exc}",
                      file=sys.stderr, flush=True)

    def _expire(self) -> None:
        now = self.clock()
        for session_id in [k for k, s in self._sessions.items()
                           if now - s.touched > IDLE_SECONDS]:
            self._close(session_id)

    @staticmethod
    def _resampler(rate: int) -> Any:
        """PyAV's resampler from ``rate`` to 16 kHz (None when it is 16 kHz already)."""
        if rate == SAMPLE_RATE:
            return None
        import av

        return av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)

    @staticmethod
    def _samples(session: _Session, pcm: bytes) -> Any:
        """16-bit little-endian mono ``pcm`` at the session's rate as 16 kHz float32."""
        import numpy

        if len(pcm) % 2:
            raise RequestError("the audio is 16-bit PCM: an even number of bytes")
        raw = numpy.frombuffer(pcm, dtype="<i2")
        if session.resampler is None or not len(raw):
            return raw.astype(numpy.float32) / 32768.0
        import av

        frame = av.AudioFrame.from_ndarray(raw.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = session.sample_rate
        out = [f.to_ndarray().reshape(-1) for f in session.resampler.resample(frame)]
        if not out:
            return numpy.zeros(0, dtype=numpy.float32)
        return numpy.concatenate(out).astype(numpy.float32) / 32768.0
