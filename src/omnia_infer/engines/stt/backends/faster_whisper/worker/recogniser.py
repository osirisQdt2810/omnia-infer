"""``FasterWhisperRecogniser``: Whisper on CTranslate2 through faster-whisper, on a CPU (int8) or
CUDA. ``FasterWhisperSettings``: what it is started with. faster-whisper and PyAV are imported
inside the methods only: they exist in this engine's env.

A candidate is scored through CTranslate2's ``Whisper.align``, as word timestamps are made: its
``text_token_probs`` are each token's probability (special tokens excluded).
"""

from __future__ import annotations

import dataclasses
import io
from typing import Any

from omnia_infer.engines.stt.backends.faster_whisper.options import FasterWhisperOptions
from omnia_infer.engines.stt.backends.faster_whisper.worker.pyav_compat import PyAvCompat
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.base import Recognition, SpeechSettings
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest
from omnia_infer.engines.stt.worker.whisper.base import WhisperRecogniser

#: How likely (0 to 1) a stretch must be speech for the detector to keep it. faster-whisper's own
#: 0.5 dropped every one of seven short words said softly into a headset (peaks near -35 dBFS), so
#: their clips came back empty; 0.15 keeps them, and still drops 10 of 11 clips of a quiet room.
SPEECH_THRESHOLD = 0.15


@dataclasses.dataclass(frozen=True)
class FasterWhisperSettings(SpeechSettings, FasterWhisperOptions):
    #: What CTranslate2 runs it on, "cpu" or "cuda"; ``compute_type`` is settled for it.
    device: str = "cpu"


class FasterWhisperRecogniser(WhisperRecogniser):
    Settings = FasterWhisperSettings
    _model: Any

    def load(self) -> None:
        import av
        from faster_whisper import WhisperModel

        PyAvCompat.patch(av)  # before any audio is decoded: faster-whisper looks it up per call
        self._model = WhisperModel(str(self.model_dir), device=self.settings.device,
                                   compute_type=self.settings.compute_type,
                                   cpu_threads=self.settings.cpu_threads)

    def describe(self) -> str:
        return f"{self.settings.device}, {self.settings.compute_type}"

    def samples_of(self, audio: bytes) -> Any:
        from faster_whisper import decode_audio

        return decode_audio(io.BytesIO(audio), sampling_rate=SAMPLE_RATE)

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
        return Recognition(tuple(self.segment(dataclasses.asdict(s)) for s in segments),
                           info.language)

    @property
    def multilingual(self) -> bool:
        return self._model.model.is_multilingual

    def encode(self, samples: Any) -> tuple[Any, int]:
        """The encoder's output, and the frames of it that hold sound."""
        import numpy

        extractor = self._model.feature_extractor
        features, window = extractor(samples), extractor.nb_max_frames
        segment = features[:, :window]
        if segment.shape[-1] < window:
            segment = numpy.pad(segment, ((0, 0), (0, window - segment.shape[-1])))
        return self._model.encode(segment), min(int(features.shape[-1]), window)

    def detect(self, clip: tuple[Any, int]) -> str:
        """Its likeliest language token (``<|en|>``)."""
        token, _probability = self._model.model.detect_language(clip[0])[0][0]
        return str(token).strip("<|>")

    def probabilities(self, clip: tuple[Any, int], language: str, text: str) -> list[float]:
        from faster_whisper.tokenizer import Tokenizer

        encoded, frames = clip
        tokenizer = Tokenizer(self._model.hf_tokenizer, self.multilingual, task="transcribe",
                              language=language)
        written = self._model.model.align(encoded, tokenizer.sot_sequence,
                                          [tokenizer.encode(text)], frames)
        return list(written[0].text_token_probs)
