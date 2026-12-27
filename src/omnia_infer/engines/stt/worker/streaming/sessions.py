"""``StreamSessions``: a recogniser's live transcriptions (1.5, D50), one ``POST /v1/audio/stream``
per chunk the gateway forwards.

``open`` makes the stream (the model has loaded by then: the gateway waited for it); each ``feed``
resamples its chunk to 16 kHz, keeps it, and answers the text heard so far, the seconds of audio
received, and ``speech_end``: where the voice was last heard (the end of the last 20 ms frame at
least :data:`VOICED_SHARE` of the loudest one so far, and above :data:`VOICED_FLOOR`), which the
gateway's endpoint reads; ``finish`` decodes the whole utterance again with the recogniser's full
context (the final pass) and closes the stream. The model decodes one thing at a time, so streams
take turns there.
"""

from __future__ import annotations

import dataclasses
import sys
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.streaming.base import Streamer
from omnia_infer.engines.stt.worker.streaming.redecode.streamer import RedecodeStreamer
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest
from omnia_infer.engines.worker.live_sessions import LiveSession, LiveSessions
from omnia_infer.engines.worker.server import RequestError

if TYPE_CHECKING:
    from omnia_infer.engines.stt.worker.transcription import Transcriber

#: The longest utterance a stream takes (seconds of audio); a feed beyond it is refused.
MAX_SECONDS = 120.0
#: A 20 ms frame is voice when its RMS is at least this share of the loudest frame so far
#: (-20 dB) ...
VOICED_SHARE = 0.1
#: ... and above this RMS (about -50 dBFS): a room's hiss is never voice.
VOICED_FLOOR = 0.003
#: The frame the voice is measured on (samples at 16 kHz).
FRAME = SAMPLE_RATE // 50


@dataclasses.dataclass
class _Stream(LiveSession):
    """One utterance: its streamer, its audio at 16 kHz, and its resampler."""

    streamer: Streamer
    language: Optional[str]
    sample_rate: int
    resampler: Any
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


class StreamSessions(LiveSessions[_Stream]):
    noun, max_open, steps = "stream", 8, ("feed", "finish")
    when_full = f"this model already holds {max_open} live transcriptions"

    def __init__(self, transcriber: "Transcriber", choice: str = "auto", *,
                 clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(clock=clock)
        self.recogniser = transcriber.recogniser
        #: What decodes takes it: these streams, and the other requests of the same model.
        self.decoding = transcriber.lock
        self.choice = choice

    def begin(self, form: MultipartForm) -> tuple[_Stream, dict[str, Any]]:
        if self.recogniser.hears != "words":
            raise RequestError(f"the model {self.recogniser.model_id!r} hears "
                               f"{self.recogniser.hears}, not words: it cannot transcribe live")
        rate, language = self.rate(form, SAMPLE_RATE), self.recogniser.language_for(
            form.get("language"))
        with self.decoding:
            streamer = self._streamer(language)
        return _Stream(streamer, language, rate, self._resampler(rate)), {
            "streamer": type(streamer).__name__, "audio_seconds": 0.0}

    def feed(self, stream: _Stream, form: MultipartForm) -> dict[str, Any]:
        """The chunk resampled, measured, kept and decoded: the text heard so far."""
        samples = self._samples(stream, self.chunk(form))
        if stream.samples + len(samples) > MAX_SECONDS * SAMPLE_RATE:
            raise RequestError(f"a live transcription takes at most {MAX_SECONDS:.0f} s of "
                               "audio")
        if len(samples):
            stream.measure(samples)
            stream.chunks.append(samples)
            stream.samples += len(samples)
        with self.decoding:
            heard = stream.streamer.feed(samples)
        return {"text": heard, "speech_end": round(stream.voiced_until / SAMPLE_RATE, 3),
                "audio_seconds": round(stream.samples / SAMPLE_RATE, 3)}

    def finish(self, stream: _Stream, form: MultipartForm) -> dict[str, Any]:
        """The final pass: the whole utterance, decoded again with the full context."""
        import numpy

        self.feed(stream, form)
        self.close(stream)
        audio = (numpy.concatenate(stream.chunks) if stream.chunks
                 else numpy.zeros(0, dtype=numpy.float32))
        seconds = len(audio) / SAMPLE_RATE
        text, language = "", stream.language or ""
        if len(audio):
            with self.decoding:
                recognition = self.recogniser.recognise(audio, RecognitionRequest(
                    language=stream.language, initial_prompt=None, word_timestamps=False,
                    temperature=0.0, vad=seconds >= 1.5))
            text = " ".join(t for t in (str(s.text).strip() for s in recognition.segments) if t)
            language = getattr(recognition.info, "language", "") or language
        return {"text": text, "language": language, "model": self.recogniser.model_id,
                "audio_seconds": round(seconds, 3)}

    def release(self, stream: _Stream) -> None:
        stream.streamer.close()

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

    @staticmethod
    def _resampler(rate: int) -> Any:
        """PyAV's resampler from ``rate`` to 16 kHz (None when it is 16 kHz already)."""
        if rate == SAMPLE_RATE:
            return None
        import av

        return av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)

    @staticmethod
    def _samples(stream: _Stream, pcm: bytes) -> Any:
        """16-bit little-endian mono ``pcm`` at the stream's rate as 16 kHz float32."""
        import numpy

        raw = numpy.frombuffer(pcm, dtype="<i2")
        if stream.resampler is None or not len(raw):
            return raw.astype(numpy.float32) / 32768.0
        import av

        frame = av.AudioFrame.from_ndarray(raw.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = stream.sample_rate
        out = [f.to_ndarray().reshape(-1) for f in stream.resampler.resample(frame)]
        if not out:
            return numpy.zeros(0, dtype=numpy.float32)
        return numpy.concatenate(out).astype(numpy.float32) / 32768.0
