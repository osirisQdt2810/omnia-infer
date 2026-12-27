"""Whisper on CTranslate2 through faster-whisper: a CPU (int8), or CUDA.

Registered as ``faster_whisper`` (the module is not named so: it imports that package, N3).
faster-whisper and PyAV are imported inside the methods only: they exist in this engine's env,
never in the other speech engines'.

Scoring (1.3) encodes the clip once and teacher-forces each candidate through CTranslate2's
``Whisper.align``: its ``text_token_probs`` are each candidate token's probability given the
audio and the tokens before it (special tokens excluded), as word timestamps use them.
"""

from __future__ import annotations

import argparse
import io
import os
from typing import Any, Mapping

from omnia_infer.engines.stt.worker.audio import PyAvCompat
from omnia_infer.engines.stt.worker.recogniser import (
    Recogniser,
    Recognition,
    register_recogniser,
)
from omnia_infer.engines.stt.worker.transcription import (
    SAMPLE_RATE,
    CandidateScore,
    RecognitionRequest,
    RequestError,
    ScoringRequest,
)

#: How likely (0 to 1) a stretch must be speech for the detector to keep it. faster-whisper's own
#: 0.5 dropped every one of seven short words said softly into a headset (peaks near -35 dBFS), so
#: their clips came back empty; 0.15 keeps them, and still drops 10 of 11 clips of a quiet room.
SPEECH_THRESHOLD = 0.15


@register_recogniser("faster_whisper")
class FasterWhisperRecogniser(Recogniser):
    """faster-whisper on CTranslate2: Whisper on a CPU (int8), or on CUDA."""

    accepts_prompt = True
    scores = True

    def __init__(self, model_dir: str, *, device: str = "cpu", compute_type: str = "int8",
                 cpu_threads: int = 0, beam_size: int = 5, dll_dirs: tuple[str, ...] = (),
                 tables: Mapping[str, Any] | None = None) -> None:
        super().__init__(model_dir, tables)
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self.dll_dirs = dll_dirs
        self._model: Any = None
        #: Windows' handles for the CUDA libraries' folders, kept for the process's life.
        self._dll_handles: list[Any] = []

    @classmethod
    def from_args(cls, namespace: argparse.Namespace) -> "FasterWhisperRecogniser":
        return cls(namespace.model_dir, device=namespace.device,
                   compute_type=namespace.compute_type, cpu_threads=namespace.cpu_threads,
                   beam_size=namespace.beam_size, dll_dirs=tuple(namespace.dll_dir),
                   tables=cls.tables_from(namespace))

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model (the CUDA libraries' folders first, on Windows)."""
        for folder in self.dll_dirs:
            if hasattr(os, "add_dll_directory") and os.path.isdir(folder):
                self._dll_handles.append(os.add_dll_directory(folder))
        import av
        from faster_whisper import WhisperModel

        PyAvCompat.patch(av)  # before any audio is decoded: faster-whisper looks it up per call
        self._model = WhisperModel(self.model_dir, device=self.device,
                                   compute_type=self.compute_type, cpu_threads=self.cpu_threads)

    def describe(self) -> str:
        return f"{self.device} ({self.compute_type})"

    def decode(self, audio: bytes) -> Any:
        from faster_whisper import decode_audio

        try:
            return decode_audio(io.BytesIO(audio), sampling_rate=SAMPLE_RATE)
        except Exception as exc:  # noqa: BLE001 - PyAV raises many kinds for a bad file
            raise RequestError(f"the file is not audio this server can decode: {exc}") from None

    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        options: dict[str, Any] = {"beam_size": self.beam_size,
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

    def score(self, samples: Any, request: ScoringRequest
              ) -> tuple[str, tuple[CandidateScore, ...]]:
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
        return language, tuple(scores)

    def _detected(self, encoded: Any) -> str:
        """The language a multilingual model hears in ``encoded``: its likeliest language
        token (``<|en|>`` -> ``en``)."""
        token, _probability = self._model.model.detect_language(encoded)[0][0]
        return str(token).strip("<|>")
