"""Audio in, samples out: what every recogniser decodes a request's file with.

    PcmDecoder   any audio PyAV opens, as 16 kHz mono float32 samples
    PyAvCompat   faster-whisper's ``av.open`` call on PyAV 19

numpy and PyAV are imported inside the methods only: an engine's env holds them, the gateway's
never does.
"""

from __future__ import annotations

import io
from typing import Any

from omnia_infer.workers.stt.transcription import SAMPLE_RATE, RequestError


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
