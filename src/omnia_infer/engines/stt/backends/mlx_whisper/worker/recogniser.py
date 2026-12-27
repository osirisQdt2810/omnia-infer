"""``MlxRecogniser``: Whisper on Apple silicon's GPU, through mlx-whisper on Metal (0.20).
``MlxWhisperSettings``: what it is started with. mlx, numpy and mlx_whisper are imported inside the
methods only: they exist in this engine's env.

mlx-whisper decodes greedily and has no voice-activity detection: ``RecognitionRequest.vad`` is
ignored, the previous window never conditions the next (``condition_on_previous_text=False``),
and with word timestamps a silence longer than two seconds that looks like a hallucination is
skipped. The words may differ from faster-whisper's; the reply's shape never does.

Scoring (1.3) reuses the model ``transcribe`` loaded (mlx-whisper's ``ModelHolder``), encodes the
clip once and teacher-forces each candidate through the decoder; each token's probability is
taken over the text tokens only (below end-of-text), as openai-whisper's word alignment does and
CTranslate2's ``align`` does for faster-whisper, so both engines score alike.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from omnia_infer.engines.stt.backends.mlx_whisper.options import MlxWhisperOptions
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.base import Recogniser, Recognition, Scores, SpeechSettings
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedInfo, RecognisedSegment
from omnia_infer.engines.stt.worker.transcription import (
    CandidateScore,
    RecognitionRequest,
    ScoringRequest,
)

#: With word timestamps: skip a silence longer than this (seconds) when it looks hallucinated.
HALLUCINATION_SILENCE_SECONDS = 2.0


@dataclasses.dataclass(frozen=True)
class MlxWhisperSettings(SpeechSettings, MlxWhisperOptions):
    """Its options, and what every recogniser is told."""


class MlxRecogniser(Recogniser):
    Settings = MlxWhisperSettings
    accepts_prompt = True
    scores = True
    _loaded = False
    _peak_mib = 0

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

        mx.set_cache_limit(self.settings.cache_limit_mib * 1024 * 1024)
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

    def score(self, samples: Any, request: ScoringRequest) -> Scores:
        import mlx.core as mx
        from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
        from mlx_whisper.decoding import detect_language
        from mlx_whisper.tokenizer import get_tokenizer
        from mlx_whisper.transcribe import ModelHolder

        # transcribe()'s own dtype (fp16), so the model it already holds is the one scored.
        model = ModelHolder.get_model(str(self.model_dir), mx.float16)
        mel = log_mel_spectrogram(samples, n_mels=model.dims.n_mels, padding=N_SAMPLES)
        segment = pad_or_trim(mel[:N_FRAMES], N_FRAMES, axis=-2).astype(mx.float16)
        encoded = model.embed_audio(segment[None])
        language = request.language
        if language is None:
            if model.is_multilingual:
                probabilities = detect_language(model, encoded, get_tokenizer(
                    True, num_languages=model.num_languages))[1][0]
                language = max(probabilities, key=probabilities.get)
            else:
                language = "en"
        tokenizer = get_tokenizer(model.is_multilingual, num_languages=model.num_languages,
                                  language=language, task="transcribe")
        start = len(tokenizer.sot_sequence)
        scores = []
        for text in request.candidates:
            tokens = tokenizer.encode(" " + text)
            sequence = [*tokenizer.sot_sequence, tokenizer.no_timestamps, *tokens]
            logits = model.logits(mx.array(sequence)[None], encoded)[0]
            rows = logits[start:start + len(tokens), :tokenizer.eot].astype(mx.float32)
            logs = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
            picked = logs[mx.arange(len(tokens)), mx.array(tokens)]
            scores.append(CandidateScore.of(text, [math.exp(float(v)) for v in picked.tolist()]))
        return Scores(language, tuple(scores))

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
