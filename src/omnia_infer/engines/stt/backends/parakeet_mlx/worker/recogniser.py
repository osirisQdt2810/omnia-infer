"""``ParakeetMlxRecogniser``: Parakeet TDT on Apple silicon's GPU through parakeet-mlx (1.2, D45).
``ParakeetMlxSettings``: what it is started with. mlx and parakeet_mlx are imported inside the
methods only.

Audio comes from PyAV (the default decoder), never parakeet-mlx's own loader, which needs an ffmpeg
binary. Its window on the GPU is bounded, so a long take is decoded piece by piece. Parakeet names
no language, and takes no prompt: a request's ``prompt`` never reaches it.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, ClassVar, Optional

from omnia_infer.engines.stt.backends.parakeet_mlx.options import ParakeetMlxOptions
from omnia_infer.engines.stt.backends.parakeet_mlx.worker.streamer import ParakeetMlxStreamer
from omnia_infer.engines.stt.worker.audio import PcmDecoder
from omnia_infer.engines.stt.worker.base import SpeechSettings
from omnia_infer.engines.stt.worker.pieces.base import HeardPiece, HeardToken, PieceRecogniser
from omnia_infer.engines.worker.runtimes.metal import MetalMemory


@dataclasses.dataclass(frozen=True)
class ParakeetMlxSettings(SpeechSettings, ParakeetMlxOptions):
    """Its options, and what every recogniser is told."""


class ParakeetMlxRecogniser(PieceRecogniser):
    Settings = ParakeetMlxSettings
    piece_seconds: ClassVar[float] = 30.0
    #: D50's bench on an M4 (2.7 % WER whole): decoding everything again every 320 ms costs
    #: 134 ms a feed at 2.7 %, the cache-aware decoder 322 ms a 480 ms feed at 4.2 % (its
    #: local attention is slow on Metal; a narrower window breaks it): redecode it is.
    auto_streamer: ClassVar[str] = "redecode"
    #: The loaded parakeet-mlx model.
    model: Any

    def load(self) -> None:
        """Cap MLX's buffer cache, load the weights in bfloat16, and warm up on one second of
        silence so Metal compiles its kernels before ``/health`` says ready."""
        import mlx.core as mx
        from parakeet_mlx import from_pretrained

        MetalMemory.cap_cache(self.settings.cache_limit_mib)
        self.model = from_pretrained(str(self.model_dir), dtype=mx.bfloat16)
        self.hear(PcmDecoder.silence())

    def native_streamer(self, language: Optional[str] = None) -> ParakeetMlxStreamer:
        return ParakeetMlxStreamer(self)

    def describe(self) -> str:
        return f"metal, peak {MetalMemory.peak_mib()} MiB, bfloat16"

    def hear(self, piece: Any) -> HeardPiece:
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        mel = get_logmel(mx.array(piece), self.model.preprocessor_config)
        result = self.model.generate(mel)[0]
        return HeardPiece(str(result.text or "").strip(), tuple(
            HeardToken(str(token.text), float(token.start),
                       float(token.start) + float(token.duration),
                       math.log(max(float(token.confidence), 1e-9)))
            for token in result.tokens))
