"""sherpa-onnx's offline recogniser on a CPU: Parakeet TDT (int8 transducer) and Moonshine
(1.2, D45).

Registered as ``sherpa_onnx`` (the module is not named so: it imports that package, N3).
sherpa_onnx is imported inside the methods only. The model's family is its own table's
``model_type``; each family names its files inside the weights' folder:

    nemo_transducer  encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt: token
                     times and log probabilities, so words, timings and a confidence
    moonshine        preprocess.onnx, encode.int8.onnx, uncached_decode.int8.onnx,
                     cached_decode.int8.onnx, tokens.txt: text only (no word timings, no
                     confidence); trained on short clips, so a take is cut into pieces of at
                     most ``max_segment_seconds`` at its quietest moments

Neither takes a prompt (a transducer's hotwords need a BPE vocabulary the v2 export lacks):
a request's ``prompt`` never reaches it.

Its own table, ``stt.sherpa_onnx``: ``model_type`` (``nemo_transducer`` | ``moonshine``),
``decoding`` (``greedy_search``), ``max_segment_seconds`` (25).
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Any, Mapping

from omnia_infer.engines.stt.worker.audio import SilenceSplitter
from omnia_infer.engines.stt.worker.recogniser import (
    Recogniser,
    Recognition,
    register_recogniser,
)
from omnia_infer.engines.stt.worker.transcript_rows import (
    RecognisedInfo,
    RecognisedSegment,
    RecognisedWord,
)
from omnia_infer.engines.stt.worker.transcription import SAMPLE_RATE, RecognitionRequest

#: Each family's files inside the weights' folder, by sherpa-onnx's keyword.
MODEL_FILES: dict[str, dict[str, str]] = {
    "nemo_transducer": {"encoder": "encoder.int8.onnx", "decoder": "decoder.int8.onnx",
                        "joiner": "joiner.int8.onnx", "tokens": "tokens.txt"},
    "moonshine": {"preprocessor": "preprocess.onnx", "encoder": "encode.int8.onnx",
                  "uncached_decoder": "uncached_decode.int8.onnx",
                  "cached_decoder": "cached_decode.int8.onnx", "tokens": "tokens.txt"},
}


@register_recogniser("sherpa_onnx")
class SherpaOnnxRecogniser(Recogniser):
    """One sherpa-onnx offline model on a CPU, loaded and warmed up once."""

    table_keys = frozenset({"model_type", "decoding", "max_segment_seconds"})

    def __init__(self, model_dir: str, *, cpu_threads: int = 0,
                 tables: Mapping[str, Any] | None = None) -> None:
        super().__init__(model_dir, tables)
        table = self.own_table()
        self.model_type = str(table.get("model_type", "nemo_transducer"))
        if self.model_type not in MODEL_FILES:
            raise SystemExit(f"stt.sherpa_onnx model_type must be one of "
                             f"{', '.join(MODEL_FILES)}, not {self.model_type!r}")
        self.decoding = str(table.get("decoding", "greedy_search"))
        self.max_segment_seconds = float(table.get("max_segment_seconds", 25))
        self.cpu_threads = cpu_threads or max(1, min(4, os.cpu_count() or 1))
        self._recogniser: Any = None

    @classmethod
    def from_args(cls, namespace: argparse.Namespace) -> "SherpaOnnxRecogniser":
        return cls(namespace.model_dir, cpu_threads=namespace.cpu_threads,
                   tables=cls.tables_from(namespace))

    @property
    def loaded(self) -> bool:
        return self._recogniser is not None

    @property
    def word_timestamps(self) -> bool:
        return self.model_type == "nemo_transducer"

    def files(self) -> dict[str, str]:
        """sherpa-onnx's keywords for this family, each a file in the weights' folder."""
        return {key: os.path.join(self.model_dir, name)
                for key, name in MODEL_FILES[self.model_type].items()}

    def load(self) -> None:
        """Build the recogniser and warm it up on one second of silence."""
        import numpy
        import sherpa_onnx

        build = sherpa_onnx.OfflineRecognizer
        if self.model_type == "nemo_transducer":
            recogniser = build.from_transducer(**self.files(), num_threads=self.cpu_threads,
                                               model_type="nemo_transducer",
                                               decoding_method=self.decoding)
        else:
            recogniser = build.from_moonshine(**self.files(), num_threads=self.cpu_threads,
                                              decoding_method=self.decoding)
        self._decode_piece(recogniser, numpy.zeros(SAMPLE_RATE, dtype=numpy.float32))
        self._recogniser = recogniser

    def describe(self) -> str:
        return f"cpu ({self.model_type}, {self.cpu_threads} threads)"

    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        segments = []
        for offset, piece in SilenceSplitter(self.max_segment_seconds).pieces(samples):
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
