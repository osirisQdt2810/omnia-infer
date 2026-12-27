"""``MlxWhisperRecogniser``: Whisper on Apple silicon's GPU, through mlx-whisper on Metal (0.20).
``MlxWhisperSettings``: what it is started with. mlx, numpy and mlx_whisper are imported inside the
methods only: they exist in this engine's env.

mlx-whisper decodes greedily and has no voice-activity detection: ``RecognitionRequest.vad`` is
ignored, the previous window never conditions the next (``condition_on_previous_text=False``),
and with word timestamps a silence longer than two seconds that looks like a hallucination is
skipped. The words may differ from another Whisper engine's; the reply's shape never does.

A candidate is scored with the model ``transcribe`` loaded (mlx-whisper's ``ModelHolder``); each
token's probability is taken over the text tokens only (below end-of-text), as openai-whisper's
word alignment does.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from omnia_infer.engines.stt.backends.mlx_whisper.options import MlxWhisperOptions
from omnia_infer.engines.stt.worker.audio import PcmDecoder
from omnia_infer.engines.stt.worker.base import Recognition, SpeechSettings
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest
from omnia_infer.engines.stt.worker.whisper.base import WhisperRecogniser
from omnia_infer.engines.worker.runtimes.metal import MetalMemory

#: With word timestamps: skip a silence longer than this (seconds) when it looks hallucinated.
HALLUCINATION_SILENCE_SECONDS = 2.0


@dataclasses.dataclass(frozen=True)
class MlxWhisperSettings(SpeechSettings, MlxWhisperOptions):
    """Its options, and what every recogniser is told."""


class MlxWhisperRecogniser(WhisperRecogniser):
    Settings = MlxWhisperSettings

    def load(self) -> None:
        """Cap MLX's buffer cache, then warm up on one second of silence: the weights load,
        Metal compiles its kernels and numba its word-alignment code before ``/health`` says
        ready, so the first answer pays for none of it."""
        import mlx_whisper

        MetalMemory.cap_cache(self.settings.cache_limit_mib)
        mlx_whisper.transcribe(PcmDecoder.silence(), **self.kwargs(RecognitionRequest(
            word_timestamps=True)))
        self._warm_alignment()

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
        return f"metal, peak {MetalMemory.peak_mib()} MiB, greedy decoding"

    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        import mlx_whisper

        result = mlx_whisper.transcribe(samples, **self.kwargs(request))
        return Recognition(tuple(map(self.segment, result.get("segments") or ())),
                           str(result.get("language") or ""))

    @property
    def _model(self) -> Any:
        """The one ``transcribe`` holds, by its own dtype (fp16)."""
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder

        return ModelHolder.get_model(str(self.model_dir), mx.float16)

    def _tokenizer(self, language: str | None = None) -> Any:
        from mlx_whisper.tokenizer import get_tokenizer

        return get_tokenizer(self._model.is_multilingual, num_languages=self._model.num_languages,
                             language=language, task="transcribe")

    @property
    def multilingual(self) -> bool:
        return self._model.is_multilingual

    def encode(self, samples: Any) -> Any:
        import mlx.core as mx
        from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim

        model = self._model
        mel = log_mel_spectrogram(samples, n_mels=model.dims.n_mels, padding=N_SAMPLES)
        segment = pad_or_trim(mel[:N_FRAMES], N_FRAMES, axis=-2).astype(mx.float16)
        return model.embed_audio(segment[None])

    def detect(self, clip: Any) -> str:
        from mlx_whisper.decoding import detect_language

        _tokens, probabilities = detect_language(self._model, clip, self._tokenizer())
        return max(probabilities[0], key=probabilities[0].get)

    def probabilities(self, clip: Any, language: str, text: str) -> list[float]:
        import mlx.core as mx

        tokenizer = self._tokenizer(language)
        start, tokens = len(tokenizer.sot_sequence), tokenizer.encode(text)
        sequence = [*tokenizer.sot_sequence, tokenizer.no_timestamps, *tokens]
        logits = self._model.logits(mx.array(sequence)[None], clip)[0]
        rows = logits[start:start + len(tokens), :tokenizer.eot].astype(mx.float32)
        logs = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
        picked = logs[mx.arange(len(tokens)), mx.array(tokens)]
        return [math.exp(float(value)) for value in picked.tolist()]

    def kwargs(self, request: RecognitionRequest) -> dict[str, Any]:
        """``request`` as ``mlx_whisper.transcribe``'s keywords: no beam size (greedy only),
        no VAD (it has none)."""
        options: dict[str, Any] = {"path_or_hf_repo": str(self.model_dir), "verbose": None,
                                   "language": request.language,
                                   "initial_prompt": request.initial_prompt,
                                   "word_timestamps": request.word_timestamps,
                                   "condition_on_previous_text": False}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.word_timestamps:
            options["hallucination_silence_threshold"] = HALLUCINATION_SILENCE_SECONDS
        return options
