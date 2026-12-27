"""Audio in, samples out: what every recogniser decodes a request's file with.

    SAMPLE_RATE     the one rate they all take
    PcmDecoder      any audio PyAV opens, as 16 kHz mono float32 samples
    PyAvCompat      faster-whisper's ``av.open`` call on PyAV 19
    SilenceSplitter a long take cut into pieces a model takes, each cut at its quietest moment

numpy and PyAV are imported inside the methods only: an engine's env holds them, the gateway's
never does.
"""

from __future__ import annotations

import io
from typing import Any, Iterator

from omnia_infer.engines.worker.server import RequestError

#: What every recogniser decodes audio to: 16 kHz mono.
SAMPLE_RATE = 16000


class PcmDecoder:
    """Audio bytes to the samples a recogniser takes, through PyAV (no ffmpeg binary needed)."""

    @staticmethod
    def decode(audio: bytes) -> Any:
        """``audio``'s first audio stream as 16 kHz mono float32 samples in -1..1.

        Raises:
            RequestError: audio PyAV cannot open or decode.
        """
        import av
        import numpy

        chunks = []
        try:
            with av.open(io.BytesIO(audio)) as container:
                stream = next(s for s in container.streams if s.type == "audio")
                resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
                for frame in container.decode(stream):
                    chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
                chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
        except Exception as exc:  # noqa: BLE001 - PyAV raises many kinds for a bad file
            raise RequestError(f"the file is not audio this server can decode: {exc}") from None
        if not chunks:
            return numpy.zeros(0, dtype=numpy.float32)
        return numpy.concatenate(chunks).astype(numpy.float32) / 32768.0


class PyAvCompat:
    """Lets ``av.open`` take the ``metadata_errors`` keyword PyAV 19 dropped."""

    #: The attribute :meth:`patch` sets on its wrapper, so a second call can recognise it.
    MARKER = "_omnia_metadata_errors_compat"

    @classmethod
    def patch(cls, av: Any) -> None:
        """Wrap ``av.open`` so a refused ``metadata_errors`` keyword is retried without it.

        faster-whisper's ``decode_audio`` opens every recording with ``av.open(...,
        metadata_errors="ignore")``; PyAV 19 removed that keyword, and every transcription failed
        with a TypeError. When PyAV refuses it, the call is retried without it; a PyAV that takes
        it gets the call unchanged, and any other TypeError propagates. Idempotent.
        """
        original = av.open
        if getattr(original, cls.MARKER, False):
            return

        def open_compat(*args: Any, **kwargs: Any) -> Any:
            try:
                return original(*args, **kwargs)
            except TypeError as exc:
                if "metadata_errors" not in kwargs or "metadata_errors" not in str(exc):
                    raise
                kwargs.pop("metadata_errors")
                return original(*args, **kwargs)

        setattr(open_compat, cls.MARKER, True)
        av.open = open_compat


class SilenceSplitter:
    """Cuts a long take into pieces of at most ``max_seconds``, each cut in the quietest 20 ms
    of the last ``search_seconds`` before the limit, so a cut falls between words. A model
    trained on short clips (Moonshine) or with a bounded window (Parakeet on the GPU) then sees
    only what it can take; a take under the limit is one piece. numpy only, no voice-activity
    model to pin."""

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
