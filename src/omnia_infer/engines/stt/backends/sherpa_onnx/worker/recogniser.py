"""``SherpaOnnxRecogniser``: sherpa-onnx's offline recogniser on a CPU (1.2, D45), for the model
families of ``families.py``. ``SherpaOnnxSettings``: what it is started with. sherpa_onnx is
imported inside the methods only.

A take longer than :data:`MAX_PIECE_SECONDS` is cut at its quietest moments and decoded piece by
piece: Moonshine was trained on short clips. No family takes a prompt (a transducer's hotwords need
a BPE vocabulary the v2 export lacks): a request's ``prompt`` never reaches it.
"""

from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path
from typing import Any

from omnia_infer.engines.stt.backends.sherpa_onnx.options import SherpaOnnxOptions
from omnia_infer.engines.stt.backends.sherpa_onnx.worker.families import FAMILIES
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE, SilenceSplitter
from omnia_infer.engines.stt.worker.base import Recogniser, Recognition, SpeechSettings
from omnia_infer.engines.stt.worker.transcript_rows import (
    RecognisedInfo,
    RecognisedSegment,
    RecognisedWord,
)
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest

#: The longest piece decoded at once (seconds).
MAX_PIECE_SECONDS = 25.0


@dataclasses.dataclass(frozen=True)
class SherpaOnnxSettings(SpeechSettings, SherpaOnnxOptions):
    #: The model's family, a row of :data:`FAMILIES` (the catalog says it).
    model_type: str = "nemo_transducer"


class SherpaOnnxRecogniser(Recogniser):
    Settings = SherpaOnnxSettings
    _recogniser: Any = None

    def __init__(self, model_id: str, model_dir: Path, settings: Any = None) -> None:
        super().__init__(model_id, model_dir, settings)
        self.family = FAMILIES[self.settings.model_type]
        self.threads = self.settings.cpu_threads or max(1, min(4, os.cpu_count() or 1))

    @property
    def loaded(self) -> bool:
        return self._recogniser is not None

    @property
    def word_timestamps(self) -> bool:
        return self.family.times_words

    def load(self) -> None:
        """Build the recogniser and warm it up on one second of silence."""
        import numpy
        import sherpa_onnx

        files = {key: str(self.model_dir / name) for key, name in self.family.files.items()}
        recogniser = getattr(sherpa_onnx.OfflineRecognizer, self.family.builder)(
            **files, **self.family.arguments, num_threads=self.threads,
            decoding_method="greedy_search")
        self._decode_piece(recogniser, numpy.zeros(SAMPLE_RATE, dtype=numpy.float32))
        self._recogniser = recogniser

    def describe(self) -> str:
        return f"cpu, {self.settings.model_type}, {self.threads} threads"

    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        segments = []
        for offset, piece in SilenceSplitter(MAX_PIECE_SECONDS).pieces(samples):
            segment = self._segment(len(segments), self._decode_piece(self._recogniser, piece),
                                    offset / SAMPLE_RATE, len(piece) / SAMPLE_RATE)
            if segment is not None:
                segments.append(segment)
        return Recognition(tuple(segments), RecognisedInfo(request.language or "",
                                                           len(samples) / SAMPLE_RATE))

    @staticmethod
    def _decode_piece(recogniser: Any, piece: Any) -> Any:
        stream = recogniser.create_stream()
        stream.accept_waveform(SAMPLE_RATE, piece)
        recogniser.decode_stream(stream)
        return stream.result

    @staticmethod
    def _segment(index: int, result: Any, offset: float,
                 seconds: float) -> RecognisedSegment | None:
        """One piece's result as a segment: words from its tokens where it has their times (a
        token starting with a space starts a word), a confidence where it has their log
        probabilities; None for a piece where nothing was said."""
        text = str(getattr(result, "text", "") or "").strip()
        if not text:
            return None
        tokens = [str(t) for t in getattr(result, "tokens", ()) or ()]
        times = [float(t) for t in getattr(result, "timestamps", ()) or ()]
        durations = [float(d) for d in getattr(result, "durations", ()) or ()]
        logprobs = [float(p) for p in getattr(result, "ys_log_probs", ()) or ()]
        words: list[RecognisedWord] = []
        if tokens and len(times) == len(tokens):
            starts = [i for i, token in enumerate(tokens) if i == 0 or token.startswith(" ")]
            for n, first in enumerate(starts):
                last = (starts[n + 1] if n + 1 < len(starts) else len(tokens)) - 1
                end = times[last] + (durations[last] if len(durations) == len(tokens)
                                     else 0.08)
                chunk = logprobs[first:last + 1] if len(logprobs) == len(tokens) else []
                probability = math.exp(sum(chunk) / len(chunk)) if chunk else 1.0
                words.append(RecognisedWord("".join(tokens[first:last + 1]),
                                            offset + times[first], offset + end, probability))
        start = words[0].start if words else offset
        end = words[-1].end if words else offset + seconds
        return RecognisedSegment(
            id=index, seek=0, start=start, end=end, text=text, tokens=(), temperature=0.0,
            avg_logprob=sum(logprobs) / len(logprobs) if logprobs else None,
            compression_ratio=0.0, no_speech_prob=0.0, words=tuple(words))
