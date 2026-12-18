"""The speech model behind the worker, loaded once: the request side, apart from the recogniser
that runs the model.

    RequestError        a request this worker refuses
    RecognitionRequest  what one request asks of a recogniser
    ScoringRequest      what one ``POST /v1/audio/score`` asks: candidate transcripts (1.3)
    CandidateScore      how likely one candidate is, as the model hears the clip (1.3)
    SpeechWorker        one model, loaded once, one transcription at a time; for a phoneme
                        recogniser also the reference text's phonemes (D46); and the scores
                        of candidate transcripts against one clip (1.3)
"""

from __future__ import annotations

import dataclasses
import math
import threading
from typing import TYPE_CHECKING, Any, Optional

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.workers.stt.transcript_rows import TranscriptRows

if TYPE_CHECKING:
    from omnia_infer.workers.stt.phonemes import Phonemizer
    from omnia_infer.workers.stt.recognisers import Recogniser, Recognition

#: Below this many seconds a clip is decoded without voice-activity detection.
VAD_MIN_SECONDS = 1.5
FORMATS = ("json", "text", "verbose_json")
#: What every recogniser decodes audio to: 16 kHz mono.
SAMPLE_RATE = 16000
#: The longest ``reference_text`` a request may send (characters); a candidate transcript too.
MAX_REFERENCE_CHARS = 1000
#: The most candidate transcripts one ``POST /v1/audio/score`` may send.
MAX_CANDIDATES = 16
#: The longest clip a score is computed on: one Whisper window (seconds).
MAX_SCORE_SECONDS = 30.0
#: The probability a token is floored at before its log is taken: a decoder that gives a token
#: no chance at all still scores a number, not minus infinity.
PROBABILITY_FLOOR = 1e-10


class RequestError(ValueError):
    """A request this server refuses: its message goes back with a 400."""


@dataclasses.dataclass(frozen=True)
class RecognitionRequest:
    """What one transcription asks of a recogniser, read from the request's form."""

    #: The spoken language, or None to let the model detect it (``.en`` models force "en").
    language: Optional[str]
    initial_prompt: Optional[str]
    word_timestamps: bool
    #: None: the backend's own temperature schedule.
    temperature: Optional[float]
    #: Voice-activity detection: on for clips of at least :data:`VAD_MIN_SECONDS`; a backend
    #: without VAD ignores it.
    vad: bool


@dataclasses.dataclass(frozen=True)
class ScoringRequest:
    """What one score asks of a recogniser (1.3): the candidate transcripts, each scored whole,
    and the spoken language (None: the model detects it)."""

    candidates: tuple[str, ...]
    language: Optional[str]


@dataclasses.dataclass(frozen=True)
class CandidateScore:
    """How likely the model finds one candidate transcript of a clip, teacher-forced: the mean
    natural-log probability of its tokens (length-normalised, so a longer candidate is not
    penalised for its length), and how many tokens that mean is over."""

    text: str
    logprob: float
    tokens: int

    @classmethod
    def of(cls, text: str, probabilities: "list[float]") -> "CandidateScore":
        """The score of ``text`` from its tokens' probabilities, each floored at
        :data:`PROBABILITY_FLOOR`."""
        logs = [math.log(max(float(p), PROBABILITY_FLOOR)) for p in probabilities]
        mean = sum(logs) / len(logs) if logs else math.log(PROBABILITY_FLOOR)
        return cls(text, round(mean, 4), len(logs))

    def row(self) -> dict[str, Any]:
        return {"text": self.text, "logprob": self.logprob, "tokens": self.tokens}


class SpeechWorker:
    """One speech model, loaded once, and the transcriptions it answers one at a time.

    ``language`` forces the spoken language (an English-only model whose id has no ``.en``);
    ``phonemizer`` turns a request's ``reference_text`` into the phonemes it should sound like,
    for a phoneme recogniser only. The reference never reaches decoding: what the model hears
    must not depend on what was expected."""

    def __init__(self, model_id: str, recogniser: "Recogniser",
                 phonemizer: Optional["Phonemizer"] = None, language: str = "") -> None:
        self.model_id = model_id
        self.recogniser = recogniser
        self.phonemizer = phonemizer
        self.language = language
        #: One transcription at a time: one model's working memory, not one per request.
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.recogniser.loaded

    @property
    def english_only(self) -> bool:
        return self.model_id.endswith(".en") or self.language == "en"

    @property
    def hears_phonemes(self) -> bool:
        return self.recogniser.output == "phonemes"

    def load(self) -> None:
        self.recogniser.load()

    def transcribe(self, form: MultipartForm) -> tuple[str, Any]:
        """``(response_format, reply)`` for one request.

        Raises:
            RequestError: an empty file, an unknown format, a bad temperature, or audio it
                cannot decode.
        """
        response_format = form.get("response_format") or "json"
        if response_format not in FORMATS:
            raise RequestError(f"response_format must be one of {', '.join(FORMATS)}, not "
                               f"{response_format!r}")
        audio = form.files.get("file", b"")
        if not audio:
            raise RequestError("no audio file in the request (the form field 'file')")
        reference_text = form.get("reference_text")
        if len(reference_text) > MAX_REFERENCE_CHARS:
            raise RequestError(f"reference_text is longer than {MAX_REFERENCE_CHARS} "
                               "characters")
        samples = self.recogniser.decode(audio)
        request = self._request(form, len(samples) / SAMPLE_RATE)
        with self._lock:
            recognition = self.recogniser.recognise(samples, request)
        reply = self._reply(response_format, list(recognition.segments), recognition.info,
                            request.word_timestamps and self.recogniser.word_timestamps)
        if self.hears_phonemes and response_format != "text":
            reply.update(self._phoneme_fields(response_format, recognition, reference_text,
                                              request.language or "en"))
        return response_format, reply

    def score(self, form: MultipartForm) -> dict[str, Any]:
        """The reply to one ``POST /v1/audio/score`` (1.3): each candidate's
        :class:`CandidateScore` against the request's clip, in the order sent.

        Raises:
            RequestError: a model that cannot score, an empty file, no candidate or too many,
                an empty or too long candidate, a clip over :data:`MAX_SCORE_SECONDS`, or audio
                it cannot decode.
        """
        if not getattr(self.recogniser, "scores", False):
            raise RequestError(f"the model {self.model_id!r} cannot score transcripts: only a "
                               "Whisper model can")
        audio = form.files.get("file", b"")
        if not audio:
            raise RequestError("no audio file in the request (the form field 'file')")
        request = self._scoring_request(form)
        samples = self.recogniser.decode(audio)
        seconds = len(samples) / SAMPLE_RATE
        if seconds > MAX_SCORE_SECONDS:
            raise RequestError(f"the clip is {seconds:.1f} s long: a score is computed on at "
                               f"most {MAX_SCORE_SECONDS:.0f} s")
        with self._lock:
            language, scores = self.recogniser.score(samples, request)
        return {"model": self.model_id, "language": language, "duration": round(seconds, 2),
                "scores": [score.row() for score in scores]}

    def _scoring_request(self, form: MultipartForm) -> ScoringRequest:
        """What ``form`` asks to score: ``candidates`` (or ``candidates[]``), repeated.

        Raises:
            RequestError: no candidate, too many, or one empty or too long.
        """
        candidates = tuple(c.strip() for c in form.all("candidates") + form.all("candidates[]"))
        if not candidates:
            raise RequestError("no candidate to score (the form field 'candidates', repeated)")
        if len(candidates) > MAX_CANDIDATES:
            raise RequestError(f"at most {MAX_CANDIDATES} candidates may be scored at once")
        if not all(candidates):
            raise RequestError("a candidate is empty")
        if any(len(c) > MAX_REFERENCE_CHARS for c in candidates):
            raise RequestError(f"a candidate is longer than {MAX_REFERENCE_CHARS} characters")
        return ScoringRequest(candidates, self.language or (
            "en" if self.english_only else (form.get("language") or None)))

    def _phoneme_fields(self, response_format: str, recognition: "Recognition",
                        reference_text: str, language: str) -> dict[str, Any]:
        """A phoneme recogniser's reply fields (D46): the alphabet it heard in, the reference
        text's phonemes word by word (when one was sent) and, for ``verbose_json``, each
        phoneme with its time and probability."""
        heard = self.recogniser.inventory
        fields: dict[str, Any] = {"phoneme_inventory": heard}
        if reference_text.strip() and self.phonemizer is not None:
            fields["reference_phonemes"] = [
                {"word": row.word, "phonemes": list(row.phonemes)}
                for row in self.phonemizer.words(reference_text, language)]
            if self.phonemizer.inventory != heard:
                fields["reference_inventory"] = self.phonemizer.inventory
        if response_format == "verbose_json":
            fields["phonemes"] = [{"phoneme": p.symbol, "start": round(p.start, 2),
                                   "end": round(p.end, 2),
                                   "probability": round(p.probability, 3)}
                                  for p in recognition.phonemes]
        return fields

    def _request(self, form: MultipartForm, seconds: float) -> RecognitionRequest:
        """What ``form`` asks for a clip of ``seconds``.

        Raises:
            RequestError: a temperature that is not a number.
        """
        granularities = form.all("timestamp_granularities[]") + form.all(
            "timestamp_granularities")
        words = "word" in granularities or form.get("word_timestamps").lower() in ("1", "true")
        temperature = None
        if form.get("temperature"):
            try:
                temperature = float(form.get("temperature"))
            except ValueError:
                raise RequestError("temperature must be a number") from None
        return RecognitionRequest(
            language=self.language or ("en" if self.english_only
                                       else (form.get("language") or None)),
            # A backend that cannot use a prompt never gets one (a phoneme recogniser above
            # all: a sounds check hears what was said, not what was expected).
            initial_prompt=(form.get("prompt") or None) if self.recogniser.accepts_prompt
            else None, word_timestamps=words,
            temperature=temperature,
            # Silero VAD drops very short speech: a one-letter answer would come back empty.
            vad=seconds >= VAD_MIN_SECONDS)

    def _reply(self, response_format: str, segments: list, info: Any, words: bool) -> Any:
        text = " ".join(part for part in (str(s.text).strip() for s in segments) if part)
        if response_format == "text":
            return text
        duration = getattr(info, "duration", None)
        reply: dict[str, Any] = {
            "text": text,
            "language": getattr(info, "language", "") or "",
            "confidence": TranscriptRows.mean_confidence(
                [s.avg_logprob for s in segments]),
            "model": self.model_id,
            "duration": round(float(duration), 2) if duration is not None else None,
        }
        if response_format == "verbose_json":
            reply = {"task": "transcribe", **reply,
                     "segments": [TranscriptRows.segment(i, s)
                                  for i, s in enumerate(segments)]}
            if words:
                reply["words"] = [TranscriptRows.word(w) for s in segments
                                 for w in (s.words or ())]
        return reply
