"""``ParakeetMlxStreamer``: Parakeet's cache-aware live decoding on Apple silicon's GPU, through
parakeet-mlx's ``StreamingParakeet`` (1.5, D50).

The encoder runs local attention over a window of ``context`` encoded frames (left, right),
keeping each layer's keys and values from chunk to chunk, so every chunk costs the same however
long the utterance has run; the transducer decodes the settled frames once and the last
``right`` frames again each time (the tentative tail). The model's attention is switched to the
local kind only while a chunk is decoded and back after it, so a whole-file transcription that
runs between two chunks (the worker takes one request at a time) decodes with its full context.
mlx and parakeet_mlx are imported inside the methods only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from omnia_infer.engines.stt.worker.streaming.base import Streamer

if TYPE_CHECKING:
    from omnia_infer.engines.stt.backends.parakeet_mlx.worker.recogniser import (
        ParakeetMlxRecogniser,
    )


class ParakeetMlxStreamer(Streamer):
    """One utterance on a loaded Parakeet model, decoded chunk by chunk with its cache."""

    def __init__(self, recogniser: "ParakeetMlxRecogniser",
                 context: tuple[int, int] = (256, 256)) -> None:
        super().__init__(recogniser)
        self.context = context
        self._model: Any = recogniser.model
        # Never entered as a context manager: that would switch the attention for its whole
        # life; each chunk switches it for itself.
        self._stream: Optional[Any] = self._model.transcribe_stream(
            context_size=context, keep_original_attention=True)

    def feed(self, samples: Any) -> str:
        import mlx.core as mx

        if self._stream is None:
            raise RuntimeError("this utterance is closed")
        if len(samples):
            encoder = self._model.encoder
            encoder.set_attention_model("rel_pos_local_attn", self.context)
            try:
                self._stream.add_audio(mx.array(samples))
            finally:
                encoder.set_attention_model("rel_pos")
        tokens = list(self._stream.finalized_tokens) + list(self._stream.draft_tokens)
        return "".join(str(token.text) for token in tokens).strip()

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            import mlx.core as mx

            stream.finalized_tokens = []
            stream.draft_tokens = []
            del stream
            mx.clear_cache()
