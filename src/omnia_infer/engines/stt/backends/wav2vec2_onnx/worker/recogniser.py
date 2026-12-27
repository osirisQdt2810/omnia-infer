"""``Wav2Vec2PhonemeRecogniser``: a wav2vec2 model on onnxruntime that hears sounds, not words (1.2,
D46). ``Wav2Vec2OnnxSettings``: what it is started with. onnxruntime and numpy are imported inside
the methods only.

The weights' folder holds the ONNX export (:data:`MODEL_FILE`), ``vocab.json`` (token -> id), the
G2P's dictionary (``g2p/``) and, optionally, ``config.json`` (its convolution strides give the
frame) and ``preprocessor_config.json`` (``do_normalize``). Decoding is greedy CTC: the most likely
token per frame, repeats collapsed and blanks dropped, each phoneme timed by its frames. A take is
padded with :data:`PAD_SECONDS` of silence each side (the model hears a lone short word much better
with room around it) and decoded in windows of :data:`WINDOW_SECONDS`. Where ``masks`` has the
request's language, only those symbols may be heard (a multilingual model then never answers an
English word with another language's phone). It never takes a prompt: a sounds check must hear what
was said, not what was expected.

It also scores (1.4, D49): each candidate's phonemes, as the G2P gives them, are mapped to the
vocabulary (:class:`PhonemeTokens`) and force-aligned to the padded clip, one window, with the CTC
forward algorithm (:class:`CtcAlignment`) over the model's own distribution (no mask, no language
model); the log-likelihood is divided by the phoneme count. The same frames give what was heard, as
a transcription hears it.
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Any, Mapping, Optional

from omnia_infer.engines.stt.backends.wav2vec2_onnx.options import Wav2Vec2OnnxOptions
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.alignment import (
    CtcAlignment,
    PhonemeTokens,
)
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.selector import (
    PhonemizerSelector,
)
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.sounds import (
    HeardPhoneme,
    ReferenceSounds,
    SoundRecognition,
    SoundScore,
)
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.base import Recogniser, Scores, SpeechSettings
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedInfo, RecognisedSegment
from omnia_infer.engines.stt.worker.transcription import (
    PROBABILITY_FLOOR,
    RecognitionRequest,
    ReplyRequest,
    ScoringRequest,
)

MODEL_FILE = "onnx/model_quantized.onnx"
#: The longest window decoded at once, and the silence laid before and after a take (seconds).
WINDOW_SECONDS, PAD_SECONDS = 30.0, 0.5

#: Tokens that are never a phoneme.
SPECIAL_TOKENS = frozenset({"<s>", "</s>", "<unk>", "<pad>", "|", "[PAD]", "[UNK]"})


@dataclasses.dataclass(frozen=True)
class Wav2Vec2OnnxSettings(SpeechSettings, Wav2Vec2OnnxOptions):
    #: ``OMNIA_INFER_G2P``: what says how the reference text sounds.
    g2p: str = "auto"
    #: The alphabet the model hears in.
    inventory: str = "espeak-ipa"
    #: Language -> the only symbols that may be heard in it.
    masks: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    #: Language -> espeak voice, for the reference.
    g2p_voices: Mapping[str, str] = dataclasses.field(default_factory=dict)


class Wav2Vec2PhonemeRecogniser(Recogniser):
    Settings = Wav2Vec2OnnxSettings
    hears = "sounds"
    scores = True
    _session: Any = None
    _reference: ReferenceSounds
    _symbols: Mapping[int, str] = {}
    _tokens = PhonemeTokens({})
    _blank = 0
    _normalize = True
    #: Samples per output frame: the product of the convolution strides (20 ms).
    frame_samples = 320

    @property
    def loaded(self) -> bool:
        return self._session is not None

    @property
    def word_timestamps(self) -> bool:
        return False

    def _read(self, name: str) -> dict:
        path = self.model_dir / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def load(self) -> None:
        """Read the vocabulary and the configs, find the G2P, open the session, and warm it up on
        one second of silence."""
        import numpy
        import onnxruntime

        self._reference = ReferenceSounds(PhonemizerSelector(
            self.settings.g2p, self.model_dir / "g2p", self.settings.g2p_voices).select(),
            self.settings.inventory)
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
        if self.settings.cpu_threads:
            options.intra_op_num_threads = self.settings.cpu_threads
        session = onnxruntime.InferenceSession(str(self.model_dir / MODEL_FILE), options,
                                               providers=["CPUExecutionProvider"])
        self._logits(session, numpy.zeros(SAMPLE_RATE, dtype=numpy.float32))
        self._session = session

    def describe(self) -> str:
        return f"cpu, {MODEL_FILE}, {self.settings.cpu_threads or 'default'} threads"

    def recognise(self, samples: Any, request: RecognitionRequest) -> SoundRecognition:
        import numpy

        pad, padded = self._padded(samples)
        window = max(self.frame_samples, int(WINDOW_SECONDS * SAMPLE_RATE))
        window -= window % self.frame_samples
        mask = self._mask(request.language, numpy)
        phonemes: list[HeardPhoneme] = []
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
        return SoundRecognition(segments, RecognisedInfo(request.language or "", seconds),
                                tuple(phonemes))

    def reply(self, found: SoundRecognition, wanted: ReplyRequest) -> Any:
        """The symbols heard, as text; and unless text is all that is wanted, the sounds."""
        reply = super().reply(found, wanted)
        if wanted.response_format != "text":
            reply.update(self._reference.fields(found, wanted))
        return reply

    def score(self, samples: Any, request: ScoringRequest) -> Scores:
        """Each candidate's mean log-likelihood per phoneme, force-aligned on the clip's frames,
        and what the clip sounds like (see the module)."""
        import numpy

        language = request.language or "en"
        pad, padded = self._padded(samples)
        log_probs = self._logits(self._session, padded)
        mask = self._mask(language, numpy)
        heard = self.collapse(log_probs + mask if mask is not None else log_probs,
                              -pad / SAMPLE_RATE)
        alignment = CtcAlignment(self._blank)
        scores = []
        for text in request.candidates:
            symbols = self._tokens.symbols(self._reference.of_candidate(text, language))
            if not symbols:
                scores.append(SoundScore.unscored(text))
                continue
            total = alignment.log_likelihood(log_probs, self._tokens.ids(symbols))
            mean = max(total / len(symbols), math.log(PROBABILITY_FLOOR))
            scores.append(SoundScore(text, round(mean, 4), len(symbols), symbols))
        return Scores(language, tuple(scores), {"phoneme_inventory": self.settings.inventory,
                                                "heard": " ".join(p.symbol for p in heard)})

    def _padded(self, samples: Any) -> tuple[int, Any]:
        """``(pad, samples padded)``: :data:`PAD_SECONDS` of silence each side."""
        import numpy

        pad = int(PAD_SECONDS * SAMPLE_RATE)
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

    def _mask(self, language: Optional[str], numpy: Any) -> Any:
        """Logit offsets keeping only the symbols ``masks`` lists for ``language`` (and the
        blank); None when it lists none for it."""
        language = (language or "en").lower()
        masks = self.settings.masks
        allowed = masks.get(language) or masks.get(language.split("-")[0])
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

    def collapse(self, log_probs: Any, offset: float) -> list[HeardPhoneme]:
        """Greedy CTC over ``log_probs`` (frames x vocabulary): one phoneme per run of the same
        non-blank token, from its first frame to the end of its last, its probability the mean
        of its frames' (``offset`` seconds added to every time)."""
        frame = self.frame_samples / SAMPLE_RATE
        best = log_probs.argmax(axis=-1)
        phonemes: list[HeardPhoneme] = []
        run_id, run_start, run_probs = -1, 0, []
        for index, token in enumerate([int(t) for t in best] + [-1]):
            if token != run_id:
                symbol = self._symbols.get(run_id, "")
                if run_id not in (-1, self._blank) and symbol and symbol not in SPECIAL_TOKENS:
                    phonemes.append(HeardPhoneme(
                        symbol, round(max(0.0, offset + run_start * frame), 3),
                        round(max(0.0, offset + index * frame), 3),
                        round(sum(run_probs) / len(run_probs), 3)))
                run_id, run_start, run_probs = token, index, []
            if token != -1:
                run_probs.append(math.exp(float(log_probs[index][token])))
        return phonemes
