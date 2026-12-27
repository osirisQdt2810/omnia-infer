"""NVIDIA's NeMo speech models on a CUDA GPU (1.5, D50): a cache-aware streaming FastConformer
transducer (Nemotron Speech Streaming), whole files and live.

Registered as ``nemo`` (the module is not named so: it imports that package, N3). torch and
nemo are imported inside the methods only. The weights are one ``.nemo`` archive in the
model's folder, restored on the GPU (never a download: the gateway fetched it). A whole file is
decoded in one pass with the widest attention the model was trained with (its full context);
a live utterance by :class:`~.streamer.NemoCacheAwareStreamer`, chunk by chunk with the
encoder's caches, at the attention window ``stream_context`` names (left, right; right 1 is
160 ms chunks). NeMo models take no prompt: a request's ``prompt`` never reaches one.

Its own table, ``stt.nemo``: ``stream_context`` (``[70, 1]``), ``file`` (the ``.nemo``
archive's name; the only one in the folder when unset).
"""

from __future__ import annotations

import argparse
import os
from typing import Any, ClassVar, Mapping, Optional

from omnia_infer.engines.stt.backends.nemo.worker.streamer import NemoCacheAwareStreamer
from omnia_infer.engines.stt.worker.base import (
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


@register_recogniser("nemo")
class NemoRecogniser(Recogniser):
    """One NeMo ASR model on a CUDA GPU, restored and warmed up once."""

    table_keys = frozenset({"stream_context", "file"})
    #: D50's bench: Nemotron's cache-aware decoding is 35 ms a 160 ms chunk on an A5000 at
    #: 0.9 % WER, against a whole pass per feed: native it is.
    auto_streamer: ClassVar[str] = "native"

    def __init__(self, model_dir: str, *, device: str = "cuda",
                 tables: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(model_dir, tables)
        table = self.own_table()
        left, right = table.get("stream_context", (70, 1))
        self.stream_context = (int(left), int(right))
        self.file = str(table.get("file", "") or "")
        self.device = device
        self._model: Any = None
        self._full_context: Optional[list] = None
        self._warm = False

    @classmethod
    def from_args(cls, namespace: argparse.Namespace) -> "NemoRecogniser":
        return cls(namespace.model_dir, device=namespace.device,
                   tables=cls.tables_from(namespace))

    @property
    def loaded(self) -> bool:
        """Restored and warmed up: ``/health`` says ready only then, since a request decoded
        during the warm-up would race it through Triton's autotuner, which one thread at a
        time may run."""
        return self._model is not None and self._warm

    @property
    def model(self) -> Any:
        """The restored NeMo model (None before :meth:`load`)."""
        return self._model

    def archive(self) -> str:
        """The ``.nemo`` archive's path: the table's ``file``, else the folder's only one.

        Raises:
            SystemExit: no archive, or several and no ``file``.
        """
        if self.file:
            return os.path.join(self.model_dir, self.file)
        found = sorted(n for n in os.listdir(self.model_dir) if n.endswith(".nemo"))
        if len(found) != 1:
            raise SystemExit(f"expected one .nemo archive in {self.model_dir}, found "
                             f"{len(found)}: set stt.nemo file")
        return os.path.join(self.model_dir, found[0])

    def load(self) -> None:
        """Restore the archive on the GPU, read its widest attention window, and warm up on
        one second of silence, whole and live."""
        import logging

        import numpy
        import torch
        from nemo.collections.asr.models import ASRModel

        logging.getLogger("nemo_logger").setLevel(logging.ERROR)
        model = ASRModel.restore_from(self.archive(), map_location=torch.device(self.device))
        model.eval()
        contexts = getattr(model.encoder, "att_context_size_all", None)
        self._full_context = list(contexts[0]) if contexts else None
        self._model = model
        silence = numpy.zeros(SAMPLE_RATE, dtype=numpy.float32)
        self.recognise(silence, RecognitionRequest(None, None, False, None, False))
        streamer = self.native_streamer()
        streamer.feed(silence)
        streamer.close()
        self._warm = True

    def describe(self) -> str:
        import torch

        peak = int(torch.cuda.max_memory_allocated() // (1024 * 1024)) if self.loaded else 0
        return f"{self.device}, peak {peak} MiB, live window {list(self.stream_context)}"

    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        """The whole clip in one pass, at the model's widest attention window."""
        import torch

        model = self._model
        if self._full_context is not None:
            model.encoder.set_default_att_context_size(self._full_context)
        with torch.inference_mode():
            hypotheses = model.transcribe([samples], batch_size=1, verbose=False,
                                          timestamps=request.word_timestamps)
        hypothesis = hypotheses[0] if isinstance(hypotheses, list) else hypotheses
        if isinstance(hypothesis, list):  # a hybrid model's (best, all) pair
            hypothesis = hypothesis[0]
        text = str(getattr(hypothesis, "text", hypothesis) or "").strip()
        seconds = len(samples) / SAMPLE_RATE
        segments = (self.segment(text, hypothesis, seconds),) if text else ()
        return Recognition(segments, RecognisedInfo(request.language or "", seconds))

    def native_streamer(self, language: Optional[str] = None) -> NemoCacheAwareStreamer:
        return NemoCacheAwareStreamer(self, self.stream_context)

    @staticmethod
    def segment(text: str, hypothesis: Any, seconds: float) -> RecognisedSegment:
        """One segment for the clip: its words with their times where the hypothesis has them
        (``timestamp["word"]``), else none."""
        stamps = (getattr(hypothesis, "timestamp", None) or {})
        rows = stamps.get("word", []) if isinstance(stamps, Mapping) else []
        words = tuple(RecognisedWord(str(row.get("word", "")), float(row.get("start", 0.0)),
                                     float(row.get("end", 0.0)), 1.0)
                      for row in rows if isinstance(row, Mapping) and row.get("word"))
        start = words[0].start if words else 0.0
        end = words[-1].end if words else seconds
        return RecognisedSegment(id=0, seek=0, start=start, end=end, text=text, tokens=(),
                                 temperature=0.0, avg_logprob=None, compression_ratio=0.0,
                                 no_speech_prob=0.0, words=words)

    @property
    def word_timestamps(self) -> bool:
        return True
