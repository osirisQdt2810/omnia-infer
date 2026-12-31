"""``TinyAsrRecogniser``: TinyASR on a CPU (D55). ``TinyAsrSettings``: what it is started with.
omnia_infer_tinyasr, TinyASR compiled (``native/rust/tinyasr``), is imported inside the methods
only.

It cuts a long recording by itself, at its speaker's pauses, and says when it heard each word, never
how sure it is. It never guesses the language: a request that names none is heard in the model's
first. A request's ``prompt`` is text whose rarer words it listens for, not a style to go on
in, as Whisper takes it.
"""

from __future__ import annotations

import dataclasses
import gzip
import os
from pathlib import Path
from typing import Any, ClassVar, Iterable

from omnia_infer.engines.stt.backends.tinyasr.options import TinyAsrOptions
from omnia_infer.engines.stt.worker.base import Recogniser, Recognition, SpeechSettings
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedSegment, RecognisedWord
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest
from omnia_infer.engines.worker.server import RequestError


@dataclasses.dataclass(frozen=True)
class TinyAsrSettings(SpeechSettings, TinyAsrOptions):
    pass


class TinyAsrRecogniser(Recogniser):
    Settings = TinyAsrSettings
    accepts_prompt: ClassVar[bool] = True
    _model: Any

    def __init__(self, model_id: str, model_dir: Path, settings: Any = None) -> None:
        super().__init__(model_id, model_dir, settings)
        self.threads = self.settings.cpu_threads or max(1, min(4, os.cpu_count() or 1))

    def load(self) -> None:
        import omnia_infer_tinyasr

        self._model = omnia_infer_tinyasr.Recogniser(
            self._unpacked("*.tzf.gz"), self._unpacked("silero_vad.onnx.gz"), self.threads)

    def _unpacked(self, pattern: str) -> bytes:
        """The one file of the model's folder that ``pattern`` names, decompressed."""
        found = sorted(self.model_dir.glob(pattern))
        if len(found) != 1:
            raise FileNotFoundError(f"the model's folder needs one {pattern}, not {len(found)}")
        return gzip.decompress(found[0].read_bytes())

    def describe(self) -> str:
        return f"cpu, {', '.join(self._model.languages)}, {self.threads} threads"

    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        import numpy

        languages = self._model.languages
        language = request.language or languages[0]
        try:
            pieces = self._model.transcribe(numpy.asarray(samples, dtype="<f4").tobytes(), language,
                                            request.initial_prompt or "")
        except ValueError:
            raise RequestError(f"this model hears {', '.join(languages)}, not "
                               f"{language!r}") from None
        return Recognition(tuple(self._segment(piece) for piece in pieces if piece), language)

    @staticmethod
    def _segment(piece: Iterable[tuple[str, float, float, bool]]) -> RecognisedSegment:
        """``piece``: its words, each with whether it is written on to the one before."""
        words = tuple(RecognisedWord(text if joined else f" {text}", start, end, 1.0)
                      for text, start, end, joined in piece)
        return RecognisedSegment(start=words[0].start, end=words[-1].end,
                                 text="".join(word.word for word in words).strip(), words=words)
