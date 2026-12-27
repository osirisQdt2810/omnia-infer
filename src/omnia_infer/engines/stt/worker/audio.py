"""Audio in, samples out: what a request's file is decoded with.

    SAMPLE_RATE   the one rate every recogniser takes
    PcmDecoder    any audio PyAV opens, as 16 kHz mono float32 samples

numpy and PyAV are imported inside the methods only: an engine's env holds them, the gateway's
never does.
"""

from __future__ import annotations

import io
from typing import Any

#: What every recogniser decodes audio to: 16 kHz mono.
SAMPLE_RATE = 16000


class PcmDecoder:
    """Audio bytes to the samples a recogniser takes, through PyAV (no ffmpeg binary needed)."""

    @staticmethod
    def decode(audio: bytes) -> Any:
        """``audio``'s first audio stream as 16 kHz mono float32 samples in -1..1. What PyAV
        raises for audio it cannot open or decode is of many kinds."""
        import av
        import numpy

        chunks = []
        with av.open(io.BytesIO(audio)) as container:
            stream = next(s for s in container.streams if s.type == "audio")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
            for frame in container.decode(stream):
                chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
            chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
        if not chunks:
            return numpy.zeros(0, dtype=numpy.float32)
        return numpy.concatenate(chunks).astype(numpy.float32) / 32768.0

    @staticmethod
    def silence(seconds: float = 1.0) -> Any:
        """Samples of nothing: what a model is warmed up on."""
        import numpy

        return numpy.zeros(int(seconds * SAMPLE_RATE), dtype=numpy.float32)
