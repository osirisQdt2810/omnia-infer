"""Parakeet TDT on Apple silicon's GPU through parakeet-mlx (1.2, D45).

Registered as ``parakeet_mlx`` (the module is not named so: it imports that package, N3). mlx
and parakeet_mlx are imported inside the methods only. Audio comes from PyAV (the default
decoder), never parakeet-mlx's own loader, which needs an ffmpeg binary. A take longer than
``chunk_seconds`` is cut at its quietest moments (``SilenceSplitter``) and each piece decoded on
its own. Parakeet takes no prompt: a request's ``prompt`` never reaches it.

Its own table, ``stt.parakeet_mlx``: ``chunk_seconds`` (30), ``stream_context`` (the live
decoder's attention window in encoded frames, left and right: ``[256, 256]``, 1.5).

It streams natively (1.5, D50): :class:`~.streamer.ParakeetMlxStreamer`, cache-aware.
"""

from __future__ import annotations

import argparse
import math
from typing import Any, ClassVar, Mapping, Optional

from omnia_infer.engines.stt.backends.parakeet_mlx.worker.streamer import ParakeetMlxStreamer
from omnia_infer.engines.stt.worker.audio import SilenceSplitter
from omnia_infer.engines.stt.worker.base import (
    Recogniser,
    Recognition,
    register_recogniser,
)
from omnia_infer.engines.stt.worker.transcript_rows import (
    RecognisedInfo,
    RecognisedSegment,
    RecognisedWord,
)
from omnia_infer.engines.stt.worker.transcription import SAMPLE_RATE, RecognitionRequest


@register_recogniser("parakeet_mlx")
class ParakeetMlxRecogniser(Recogniser):
    """One Parakeet model on Metal, loaded in bfloat16 and warmed up once."""

    table_keys = frozenset({"chunk_seconds", "stream_context"})
    #: D50's bench on an M4 (2.7 % WER whole): decoding everything again every 320 ms costs
    #: 134 ms a feed at 2.7 %, the cache-aware decoder 322 ms a 480 ms feed at 4.2 % (its
    #: local attention is slow on Metal; a narrower window breaks it): redecode it is.
    auto_streamer: ClassVar[str] = "redecode"

    def __init__(self, model_dir: str, *, cache_limit_mib: int = 256,
                 tables: Mapping[str, Any] | None = None) -> None:
        super().__init__(model_dir, tables)
        self.cache_limit_mib = cache_limit_mib
        table = self.own_table()
        self.chunk_seconds = float(table.get("chunk_seconds", 30))
        left, right = table.get("stream_context", (256, 256))
        self.stream_context = (int(left), int(right))
        self._model: Any = None
        self._peak_mib = 0

    @classmethod
    def from_args(cls, namespace: argparse.Namespace) -> "ParakeetMlxRecogniser":
        return cls(namespace.model_dir, cache_limit_mib=namespace.cache_limit_mib,
                   tables=cls.tables_from(namespace))

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Cap MLX's buffer cache, load the weights in bfloat16, and warm up on one second of
        silence so Metal compiles its kernels before ``/health`` says ready."""
        import mlx.core as mx
        import numpy
        from parakeet_mlx import from_pretrained

        mx.set_cache_limit(self.cache_limit_mib * 1024 * 1024)
        model = from_pretrained(self.model_dir, dtype=mx.bfloat16)
        self._decode_piece(model, numpy.zeros(SAMPLE_RATE, dtype=numpy.float32))
        self._peak_mib = int(mx.get_peak_memory() // (1024 * 1024))
        self._model = model

    @property
    def model(self) -> Any:
        """The loaded parakeet-mlx model (None before :meth:`load`)."""
        return self._model

    def native_streamer(self, language: Optional[str] = None) -> ParakeetMlxStreamer:
        return ParakeetMlxStreamer(self, self.stream_context)

    def describe(self) -> str:
        return f"metal, peak {self._peak_mib} MiB, bfloat16"

    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        segments = []
        for offset, piece in SilenceSplitter(self.chunk_seconds).pieces(samples):
            segment = self._segment(len(segments), self._decode_piece(self._model, piece),
                                    offset / SAMPLE_RATE)
            if segment is not None:
                segments.append(segment)
        # Parakeet names no language: the one asked for (or forced, for v2), else none.
        return Recognition(tuple(segments), RecognisedInfo(request.language or "",
                                                           len(samples) / SAMPLE_RATE))

    @staticmethod
    def _decode_piece(model: Any, piece: Any) -> Any:
        """One piece's ``AlignedResult`` (its mel spectrogram from float32 samples)."""
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        return model.generate(get_logmel(mx.array(piece), model.preprocessor_config))[0]

    @staticmethod
    def _segment(index: int, result: Any, offset: float) -> RecognisedSegment | None:
        """One piece's result as a segment, its tokens joined into words (a token starting with
        a space starts a word); None for a piece where nothing was said."""
        tokens = list(getattr(result, "tokens", ()) or ())
        text = str(getattr(result, "text", "") or "").strip()
        if not tokens or not text:
            return None
        words: list[RecognisedWord] = []
        current: list[Any] = []
        for token in tokens + [None]:
            if token is None or (current and str(token.text).startswith(" ")):
                if current:
                    words.append(RecognisedWord(
                        "".join(str(t.text) for t in current), offset + float(current[0].start),
                        offset + float(current[-1].start) + float(current[-1].duration),
                        math.prod(float(t.confidence) for t in current) ** (1 / len(current))))
                current = []
            if token is not None:
                current.append(token)
        logprob = sum(math.log(max(float(t.confidence), 1e-9)) for t in tokens) / len(tokens)
        return RecognisedSegment(
            id=index, seek=0, start=words[0].start, end=words[-1].end, text=text, tokens=(),
            temperature=0.0, avg_logprob=logprob, compression_ratio=0.0, no_speech_prob=0.0,
            words=tuple(words))
