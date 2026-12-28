"""``SherpaOnnxRecogniser``: sherpa-onnx's offline recogniser on a CPU (1.2, D45), for the model
families of ``families.py``. ``SherpaOnnxSettings``: what it is started with. sherpa_onnx is
imported inside the methods only.

Moonshine was trained on short clips, so a long take is decoded piece by piece. No family names a
language, and none takes a prompt (a transducer's hotwords need a BPE vocabulary the v2 export
lacks): a request's ``prompt`` never reaches it.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any, ClassVar

from omnia_infer.engines.stt.backends.sherpa_onnx.options import SherpaOnnxOptions
from omnia_infer.engines.stt.backends.sherpa_onnx.worker.families import FAMILIES
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE, PcmDecoder
from omnia_infer.engines.stt.worker.base import SpeechSettings
from omnia_infer.engines.stt.worker.pieces.base import HeardPiece, HeardToken, PieceRecogniser

#: How long a token lasts where the model says only when it starts (seconds).
TOKEN_SECONDS = 0.08


@dataclasses.dataclass(frozen=True)
class SherpaOnnxSettings(SpeechSettings, SherpaOnnxOptions):
    #: The model's family, a row of :data:`FAMILIES` (the catalog says it).
    model_type: str = "nemo_transducer"


class SherpaOnnxRecogniser(PieceRecogniser):
    Settings = SherpaOnnxSettings
    piece_seconds: ClassVar[float] = 25.0
    _recogniser: Any

    def __init__(self, model_id: str, model_dir: Path, settings: Any = None) -> None:
        super().__init__(model_id, model_dir, settings)
        self.family = FAMILIES[self.settings.model_type]
        self.threads = self.settings.cpu_threads or max(1, min(4, os.cpu_count() or 1))

    @property
    def word_timestamps(self) -> bool:
        return self.family.times_words

    def load(self) -> None:
        """Build the recogniser and warm it up on one second of silence."""
        import sherpa_onnx

        files = {key: str(self.model_dir / name) for key, name in self.family.files.items()}
        self._recogniser = getattr(sherpa_onnx.OfflineRecognizer, self.family.builder)(
            **files, **self.family.arguments, num_threads=self.threads,
            decoding_method="greedy_search")
        self.hear(PcmDecoder.silence())

    def describe(self) -> str:
        return f"cpu, {self.settings.model_type}, {self.threads} threads"

    def hear(self, piece: Any) -> HeardPiece:
        stream = self._recogniser.create_stream()
        stream.accept_waveform(SAMPLE_RATE, piece)
        self._recogniser.decode_stream(stream)
        result = stream.result
        return HeardPiece(str(result.text or "").strip(), self._tokens(result))

    @staticmethod
    def _tokens(result: Any) -> tuple[HeardToken, ...]:
        """Its tokens, where it says when each was heard; it may leave out how long one lasts, and
        how sure it is."""
        tokens, starts = list(result.tokens), list(result.timestamps)
        if len(starts) != len(tokens):
            return ()
        lasting, logprobs = list(result.durations), list(result.ys_log_probs)
        lasting = lasting if len(lasting) == len(tokens) else [TOKEN_SECONDS] * len(tokens)
        logprobs = logprobs if len(logprobs) == len(tokens) else [None] * len(tokens)
        return tuple(HeardToken(str(text), float(start), float(start) + float(seconds),
                                None if logprob is None else float(logprob))
                     for text, start, seconds, logprob in zip(tokens, starts, lasting, logprobs,
                                                              strict=True))
