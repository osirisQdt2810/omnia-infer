"""A wav2vec2 phoneme recogniser on onnxruntime: sounds, not words (1.2, D46).

Registered as ``wav2vec2_onnx``. onnxruntime and numpy are imported inside the methods only.
The weights' folder holds the ONNX export (``model_file``), ``vocab.json`` (token -> id) and,
optionally, ``config.json`` (its convolution strides give the frame) and
``preprocessor_config.json`` (``do_normalize``). Decoding is greedy CTC: the most likely token
per frame, repeats collapsed and blanks dropped, each phoneme timed by its frames. A take is
padded with ``pad_seconds`` of silence each side (the model hears a lone short word much better
with room around it) and decoded in windows of ``window_seconds``. Where its table has a
``masks`` entry for the request's language, only those symbols may be heard (a multilingual
model then never answers an English word with another language's phone). It never takes a
prompt: a sounds check must hear what was said, not what was expected.

It also scores (1.4, D49): each candidate's phonemes (the worker's G2P gives them) are mapped to
the vocabulary (:class:`PhonemeTokens`) and force-aligned to the padded clip, one window, with
the CTC forward algorithm (:class:`CtcAlignment`) over the model's own distribution (no mask, no
language model); the log-likelihood is divided by the phoneme count. The same frames give what
was heard, as a transcription hears it.

Its own table, ``stt.wav2vec2_onnx``: ``model_file`` (``onnx/model_quantized.onnx``),
``inventory`` (``espeak-ipa``), ``window_seconds`` (30), ``pad_seconds`` (0.5), ``masks``
(language -> symbols), ``g2p_voices`` (language -> espeak voice, for the reference).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Mapping

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.alignment import (
    CtcAlignment,
    PhonemeTokens,
)
from omnia_infer.engines.stt.worker.base import (
    RecognisedPhoneme,
    Recogniser,
    Recognition,
    SoundScores,
    register_recogniser,
)
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedInfo, RecognisedSegment
from omnia_infer.engines.stt.worker.transcription import (
    PROBABILITY_FLOOR,
    SAMPLE_RATE,
    CandidateScore,
    RecognitionRequest,
    ScoringRequest,
)

#: Tokens that are never a phoneme.
SPECIAL_TOKENS = frozenset({"<s>", "</s>", "<unk>", "<pad>", "|", "[PAD]", "[UNK]"})


@register_recogniser("wav2vec2_onnx")
class Wav2Vec2PhonemeRecogniser(Recogniser):
    """One wav2vec2 CTC phoneme model on a CPU, loaded and warmed up once."""

    output = "phonemes"
    scores = True
    table_keys = frozenset({"model_file", "inventory", "window_seconds", "pad_seconds",
                            "masks", "g2p_voices"})

    def __init__(self, model_dir: str, *, cpu_threads: int = 0,
                 tables: Mapping[str, Any] | None = None) -> None:
        super().__init__(model_dir, tables)
        table = self.own_table()
        self.model_file = str(table.get("model_file", "onnx/model_quantized.onnx"))
        self._inventory = str(table.get("inventory", "espeak-ipa"))
        self.window_seconds = float(table.get("window_seconds", 30))
        self.pad_seconds = float(table.get("pad_seconds", 0.5))
        self.masks: Mapping[str, Any] = dict(table.get("masks") or {})
        #: Language -> espeak voice for the reference phonemes (the worker's G2P reads it).
        self.g2p_voices: Mapping[str, str] = dict(table.get("g2p_voices") or {})
        self.cpu_threads = cpu_threads
        self._session: Any = None
        self._symbols: dict[int, str] = {}
        self._tokens = PhonemeTokens({})
        self._blank = 0
        self._normalize = True
        #: Samples per output frame: the product of the convolution strides (20 ms).
        self.frame_samples = 320

    @classmethod
    def from_args(cls, namespace: argparse.Namespace) -> "Wav2Vec2PhonemeRecogniser":
        return cls(namespace.model_dir, cpu_threads=namespace.cpu_threads,
                   tables=cls.tables_from(namespace))

    @property
    def loaded(self) -> bool:
        return self._session is not None

    @property
    def word_timestamps(self) -> bool:
        return False

    @property
    def inventory(self) -> str:
        return self._inventory

    def _read(self, name: str) -> dict:
        path = os.path.join(self.model_dir, name)
        if not os.path.isfile(path):
            return {}
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    def load(self) -> None:
        """Read the vocabulary and the configs, open the session, and warm it up on one second
        of silence."""
        import numpy
        import onnxruntime

        vocab = self._read("vocab.json")
        if not vocab:
            raise FileNotFoundError(f"no vocab.json in {self.model_dir}")
        self._symbols = {int(i): str(token) for token, i in vocab.items()}
        self._blank = int(vocab.get("<pad>", vocab.get("[PAD]", 0)))
        self._tokens = PhonemeTokens(vocab, tuple(SPECIAL_TOKENS))
        config = self._read("config.json")
        strides = config.get("conv_stride") or []
        if strides:
            self.frame_samples = math.prod(int(s) for s in strides)
        self._normalize = bool(self._read("preprocessor_config.json").get("do_normalize", True))
        options = onnxruntime.SessionOptions()
        if self.cpu_threads:
            options.intra_op_num_threads = self.cpu_threads
        session = onnxruntime.InferenceSession(os.path.join(self.model_dir, self.model_file),
                                               options, providers=["CPUExecutionProvider"])
        self._logits(session, numpy.zeros(SAMPLE_RATE, dtype=numpy.float32))
        self._session = session

    def describe(self) -> str:
        threads = self.cpu_threads or "default"
        return f"cpu ({self.model_file}, {threads} threads)"

    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        import numpy

        pad, padded = self._padded(samples)
        window = max(self.frame_samples, int(self.window_seconds * SAMPLE_RATE))
        window -= window % self.frame_samples
        mask = self._mask(request.language, numpy)
        phonemes: list[RecognisedPhoneme] = []
        for start, end in self.windows(len(padded), window):
            logits = self._logits(self._session, padded[start:end])
            phonemes += self.collapse(logits + mask if mask is not None else logits,
                                      (start - pad) / SAMPLE_RATE)
        seconds = len(samples) / SAMPLE_RATE
        segments: tuple[RecognisedSegment, ...] = ()
        if phonemes:
            mean = sum(p.probability for p in phonemes) / len(phonemes)
            segments = (RecognisedSegment(
                id=0, seek=0, start=phonemes[0].start, end=phonemes[-1].end,
                text=" ".join(p.symbol for p in phonemes), tokens=(), temperature=0.0,
                avg_logprob=math.log(max(mean, 1e-9)), compression_ratio=0.0,
                no_speech_prob=0.0),)
        return Recognition(segments, RecognisedInfo(request.language or "", seconds),
                           tuple(phonemes))

    def score_sounds(self, samples: Any, request: ScoringRequest) -> SoundScores:
        """What ``samples`` (at most one score's clip) sound like, and each candidate's mean
        log-likelihood per phoneme, force-aligned on the same frames (see the module)."""
        import numpy

        pad, padded = self._padded(samples)
        log_probs = self._logits(self._session, padded)
        mask = self._mask(request.language, numpy)
        heard = self.collapse(log_probs + mask if mask is not None else log_probs,
                              -pad / SAMPLE_RATE)
        alignment = CtcAlignment(self._blank)
        sounds = request.phonemes or ((),) * len(request.candidates)
        scores = []
        for text, phonemes in zip(request.candidates, sounds, strict=True):
            symbols = self._tokens.symbols(phonemes)
            if not symbols:
                scores.append(CandidateScore.unscored(text))
                continue
            total = alignment.log_likelihood(log_probs, self._tokens.ids(symbols))
            mean = max(total / len(symbols), math.log(PROBABILITY_FLOOR))
            scores.append(CandidateScore(text, round(mean, 4), len(symbols), symbols))
        return SoundScores(tuple(heard), tuple(scores))

    def _padded(self, samples: Any) -> tuple[int, Any]:
        """``(pad, samples padded)``: :attr:`pad_seconds` of silence each side."""
        import numpy

        pad = int(self.pad_seconds * SAMPLE_RATE)
        return pad, numpy.concatenate([numpy.zeros(pad, dtype=numpy.float32),
                                       numpy.asarray(samples, dtype=numpy.float32),
                                       numpy.zeros(pad, dtype=numpy.float32)])

    @staticmethod
    def windows(total: int, window: int) -> list[tuple[int, int]]:
        """``(start, end)`` of each window over ``total`` samples; a tail under one second
        joins the window before it (the model needs some audio to hear anything)."""
        bounds = [(start, min(start + window, total)) for start in range(0, total, window)]
        if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < SAMPLE_RATE:
            tail = bounds.pop()
            bounds[-1] = (bounds[-1][0], tail[1])
        return bounds

    def _mask(self, language: str | None, numpy: Any) -> Any:
        """Logit offsets keeping only the symbols ``masks`` lists for ``language`` (and the
        blank); None when it lists none for it."""
        language = (language or "en").lower()
        allowed = self.masks.get(language) or self.masks.get(language.split("-")[0])
        if not allowed:
            return None
        ids = {i for i, symbol in self._symbols.items() if symbol in set(allowed)}
        ids.add(self._blank)
        mask = numpy.full(max(self._symbols) + 1, -1e9, dtype=numpy.float32)
        mask[sorted(ids)] = 0.0
        return mask

    def _logits(self, session: Any, piece: Any) -> Any:
        """``piece``'s per-frame log probabilities (frames x vocabulary)."""
        import numpy

        values = numpy.asarray(piece, dtype=numpy.float32)
        if self._normalize and len(values):
            values = (values - values.mean()) / numpy.sqrt(values.var() + 1e-7)
        name = session.get_inputs()[0].name
        logits = session.run(None, {name: values[None, :]})[0][0]
        shifted = logits - logits.max(axis=-1, keepdims=True)
        return shifted - numpy.log(numpy.exp(shifted).sum(axis=-1, keepdims=True))

    def collapse(self, log_probs: Any, offset: float) -> list[RecognisedPhoneme]:
        """Greedy CTC over ``log_probs`` (frames x vocabulary): one phoneme per run of the same
        non-blank token, from its first frame to the end of its last, its probability the mean
        of its frames' (``offset`` seconds added to every time)."""
        frame = self.frame_samples / SAMPLE_RATE
        best = log_probs.argmax(axis=-1)
        phonemes: list[RecognisedPhoneme] = []
        run_id, run_start, run_probs = -1, 0, []
        for index, token in enumerate([int(t) for t in best] + [-1]):
            if token != run_id:
                symbol = self._symbols.get(run_id, "")
                if run_id not in (-1, self._blank) and symbol and symbol not in SPECIAL_TOKENS:
                    phonemes.append(RecognisedPhoneme(
                        symbol, round(max(0.0, offset + run_start * frame), 3),
                        round(max(0.0, offset + index * frame), 3),
                        round(sum(run_probs) / len(run_probs), 3)))
                run_id, run_start, run_probs = token, index, []
            if token != -1:
                run_probs.append(math.exp(float(log_probs[index][token])))
        return phonemes
