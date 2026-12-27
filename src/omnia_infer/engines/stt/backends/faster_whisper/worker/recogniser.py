"""``FasterWhisperRecogniser``: Whisper on CTranslate2 through faster-whisper, on a CPU (int8) or
CUDA. ``FasterWhisperSettings``: what it is started with. faster-whisper and PyAV are imported
inside the methods only: they exist in this engine's env.

Scoring (1.3) encodes the clip once and teacher-forces each candidate through CTranslate2's
``Whisper.align``: its ``text_token_probs`` are each candidate token's probability given the
audio and the tokens before it (special tokens excluded), as word timestamps use them.
"""

from __future__ import annotations

import dataclasses
import io
from typing import Any

from omnia_infer.engines.stt.backends.faster_whisper.options import FasterWhisperOptions
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE, PyAvCompat
from omnia_infer.engines.stt.worker.base import Recogniser, Recognition, Scores, SpeechSettings
from omnia_infer.engines.stt.worker.transcription import (
    CandidateScore,
    RecognitionRequest,
    ScoringRequest,
)
from omnia_infer.engines.worker.server import RequestError

#: How likely (0 to 1) a stretch must be speech for the detector to keep it. faster-whisper's own
#: 0.5 dropped every one of seven short words said softly into a headset (peaks near -35 dBFS), so
#: their clips came back empty; 0.15 keeps them, and still drops 10 of 11 clips of a quiet room.
SPEECH_THRESHOLD = 0.15


@dataclasses.dataclass(frozen=True)
class FasterWhisperSettings(SpeechSettings, FasterWhisperOptions):
    #: What CTranslate2 runs it on, "cpu" or "cuda"; ``compute_type`` is settled for it.
    device: str = "cpu"


class FasterWhisperRecogniser(Recogniser):
    Settings = FasterWhisperSettings
    accepts_prompt = True
    scores = True
    _model: Any = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        import av
        from faster_whisper import WhisperModel

        PyAvCompat.patch(av)  # before any audio is decoded: faster-whisper looks it up per call
        self._model = WhisperModel(str(self.model_dir), device=self.settings.device,
                                   compute_type=self.settings.compute_type,
                                   cpu_threads=self.settings.cpu_threads)

    def describe(self) -> str:
        return f"{self.settings.device}, {self.settings.compute_type}"

    def decode(self, audio: bytes) -> Any:
        from faster_whisper import decode_audio

        try:
            return decode_audio(io.BytesIO(audio), sampling_rate=SAMPLE_RATE)
        except Exception as exc:  # noqa: BLE001 - PyAV raises many kinds for a bad file
            raise RequestError(f"the file is not audio this server can decode: {exc}") from None

    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        options: dict[str, Any] = {"beam_size": self.settings.beam_size,
                                   "word_timestamps": request.word_timestamps,
                                   "language": request.language,
                                   "initial_prompt": request.initial_prompt,
                                   "vad_filter": request.vad}
        if request.vad:
            options["vad_parameters"] = {"threshold": SPEECH_THRESHOLD}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        segments, info = self._model.transcribe(samples, **options)
        return Recognition(tuple(segments), info)

    def score(self, samples: Any, request: ScoringRequest) -> Scores:
        import numpy
        from faster_whisper.tokenizer import Tokenizer

        model = self._model
        features = model.feature_extractor(samples)
        window = model.feature_extractor.nb_max_frames
        frames = min(int(features.shape[-1]), window)
        segment = features[:, :window]
        if segment.shape[-1] < window:
            segment = numpy.pad(segment, ((0, 0), (0, window - segment.shape[-1])))
        encoded = model.encode(segment)
        multilingual = model.model.is_multilingual
        language = request.language or (self._detected(encoded) if multilingual else "en")
        tokenizer = Tokenizer(model.hf_tokenizer, multilingual, task="transcribe",
                              language=language)
        scores = []
        for text in request.candidates:
            # Whisper writes a transcript's first word after a space: score it as it would.
            tokens = tokenizer.encode(" " + text)
            result = model.model.align(encoded, tokenizer.sot_sequence, [tokens], frames)[0]
            scores.append(CandidateScore.of(text, list(result.text_token_probs)))
        return Scores(language, tuple(scores))

    def _detected(self, encoded: Any) -> str:
        """The language a multilingual model hears in ``encoded``: its likeliest language
        token (``<|en|>`` -> ``en``)."""
        token, _probability = self._model.model.detect_language(encoded)[0][0]
        return str(token).strip("<|>")
