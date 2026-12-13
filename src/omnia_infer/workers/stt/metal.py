"""Whisper on Apple silicon's GPU: mlx-whisper on Metal, behind the same speech worker (0.20).

    PcmDecoder      any audio PyAV opens, as 16 kHz mono float32 samples
    MlxRecogniser   one MLX Whisper model, loaded and warmed up once

mlx, numpy, PyAV and mlx_whisper are imported inside the methods only: they exist in the
mlx_whisper engine's env, never in faster-whisper's, and this module is imported by ``app.py``
in both.

mlx-whisper decodes greedily and has no voice-activity detection: ``RecognitionRequest.vad`` is
ignored, the previous window never conditions the next (``condition_on_previous_text=False``),
and with word timestamps a silence longer than two seconds that looks like a hallucination is
skipped. The words may differ from faster-whisper's; the reply's shape never does.
"""

from __future__ import annotations

import io
from typing import Any

from omnia_infer.workers.stt.transcript_rows import RecognisedInfo, RecognisedSegment
from omnia_infer.workers.stt.whisper import SAMPLE_RATE, RecognitionRequest, RequestError

#: With word timestamps: skip a silence longer than this (seconds) when it looks hallucinated.
HALLUCINATION_SILENCE_SECONDS = 2.0


class PcmDecoder:
    """Audio bytes to the samples Whisper takes, through PyAV (no ffmpeg binary needed)."""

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


class MlxRecogniser:
    """One Whisper model on Metal through mlx-whisper, loaded and warmed up once."""

    def __init__(self, model_dir: str, *, cache_limit_mib: int = 256) -> None:
        self.model_dir = model_dir
        self.cache_limit_mib = cache_limit_mib
        self._loaded = False
        self._peak_mib = 0

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Cap MLX's buffer cache, then warm up on one second of silence: the weights load,
        Metal compiles its kernels and numba its word-alignment code before ``/health`` says
        ready, so the first answer pays for none of it."""
        import mlx.core as mx
        import mlx_whisper
        import numpy

        mx.set_cache_limit(self.cache_limit_mib * 1024 * 1024)
        silence = numpy.zeros(SAMPLE_RATE, dtype=numpy.float32)
        mlx_whisper.transcribe(silence, **self.kwargs(RecognitionRequest(
            language=None, initial_prompt=None, word_timestamps=True, temperature=None,
            vad=False)))
        self._warm_alignment()
        self._peak_mib = int(mx.get_peak_memory() // (1024 * 1024))
        self._loaded = True

    @staticmethod
    def _warm_alignment() -> None:
        """Compile mlx-whisper's numba DTW (silence aligns no word, so the warm-up never
        reaches it); a version without it is left alone."""
        import numpy

        try:
            from mlx_whisper import timing
        except ImportError:
            return
        timing.dtw(numpy.zeros((2, 2), dtype=numpy.float32))  # the alignment matrix's dtype

    def describe(self) -> str:
        return f"metal, peak {self._peak_mib} MiB, greedy decoding"

    def decode(self, audio: bytes) -> Any:
        return PcmDecoder.decode(audio)

    def recognise(self, samples: Any, request: RecognitionRequest
                  ) -> tuple[list[RecognisedSegment], RecognisedInfo]:
        import mlx_whisper

        result = mlx_whisper.transcribe(samples, **self.kwargs(request))
        segments = [RecognisedSegment.from_dict(row) for row in result.get("segments") or ()]
        return segments, RecognisedInfo(str(result.get("language") or ""),
                                        len(samples) / SAMPLE_RATE)

    def kwargs(self, request: RecognitionRequest) -> dict[str, Any]:
        """``request`` as ``mlx_whisper.transcribe``'s keywords: no beam size (greedy only),
        no VAD (it has none)."""
        options: dict[str, Any] = {"path_or_hf_repo": self.model_dir, "verbose": None,
                                   "language": request.language,
                                   "initial_prompt": request.initial_prompt,
                                   "word_timestamps": request.word_timestamps,
                                   "condition_on_previous_text": False}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.word_timestamps:
            options["hallucination_silence_threshold"] = HALLUCINATION_SILENCE_SECONDS
        return options
