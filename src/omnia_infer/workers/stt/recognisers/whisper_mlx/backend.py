"""Whisper on Apple silicon's GPU: mlx-whisper on Metal, behind the same speech worker (0.20).

Registered as ``mlx_whisper`` (the module is not named so: it imports that package, N3). mlx,
numpy and mlx_whisper are imported inside the methods only: they exist in the mlx_whisper
engine's env, never in the other speech engines'.

mlx-whisper decodes greedily and has no voice-activity detection: ``RecognitionRequest.vad`` is
ignored, the previous window never conditions the next (``condition_on_previous_text=False``),
and with word timestamps a silence longer than two seconds that looks like a hallucination is
skipped. The words may differ from faster-whisper's; the reply's shape never does.
"""

from __future__ import annotations

import argparse
from typing import Any, Mapping

from omnia_infer.workers.stt.recognisers.base import (
    Recogniser,
    Recognition,
    register_recogniser,
)
from omnia_infer.workers.stt.transcript_rows import RecognisedInfo, RecognisedSegment
from omnia_infer.workers.stt.transcription import SAMPLE_RATE, RecognitionRequest

#: With word timestamps: skip a silence longer than this (seconds) when it looks hallucinated.
HALLUCINATION_SILENCE_SECONDS = 2.0


@register_recogniser("mlx_whisper")
class MlxRecogniser(Recogniser):
    """One Whisper model on Metal through mlx-whisper, loaded and warmed up once."""

    accepts_prompt = True

    def __init__(self, model_dir: str, *, cache_limit_mib: int = 256,
                 tables: Mapping[str, Any] | None = None) -> None:
        super().__init__(model_dir, tables)
        self.cache_limit_mib = cache_limit_mib
        self._loaded = False
        self._peak_mib = 0

    @classmethod
    def from_args(cls, namespace: argparse.Namespace) -> "MlxRecogniser":
        return cls(namespace.model_dir, cache_limit_mib=namespace.cache_limit_mib,
                   tables=cls.tables_from(namespace))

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

    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        import mlx_whisper

        result = mlx_whisper.transcribe(samples, **self.kwargs(request))
        segments = tuple(RecognisedSegment.from_dict(row) for row in result.get("segments") or ())
        return Recognition(segments, RecognisedInfo(str(result.get("language") or ""),
                                                    len(samples) / SAMPLE_RATE))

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
