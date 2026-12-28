"""The request side of a recogniser: a form read and checked, the model asked, its reply.

    RecognitionRequest  what one transcription asks of the model
    ReplyRequest        what its reply is to hold
    ScoringRequest      what one ``POST /v1/audio/score`` asks: candidate transcripts (1.3)
    CandidateScore      how likely one candidate is, as the model hears the clip
    Transcriber         one recogniser, asked one request at a time
"""

from __future__ import annotations

import dataclasses
import math
import threading
from typing import TYPE_CHECKING, Any, Optional

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.worker.server import RequestError

if TYPE_CHECKING:
    from omnia_infer.engines.stt.worker.base import Recogniser

#: Below this many seconds a clip is decoded without voice-activity detection.
VAD_MIN_SECONDS = 1.5
FORMATS = ("json", "text", "verbose_json")
#: The longest ``reference_text`` a request may send (characters); a candidate transcript too.
MAX_REFERENCE_CHARS = 1000
#: The most candidate transcripts one ``POST /v1/audio/score`` may send.
MAX_CANDIDATES = 16
#: The longest clip a score is computed on: one Whisper window (seconds).
MAX_SCORE_SECONDS = 30.0
#: The probability a token is floored at before its log is taken: a decoder that gives a token
#: no chance at all still scores a number, not minus infinity.
PROBABILITY_FLOOR = 1e-10


@dataclasses.dataclass(frozen=True)
class RecognitionRequest:
    """What one transcription asks of a recogniser, read from the request's form."""

    #: The spoken language, or None to let the model detect it (``Recogniser.language_for``).
    language: Optional[str] = None
    initial_prompt: Optional[str] = None
    word_timestamps: bool = False
    #: None: the engine's own temperature schedule.
    temperature: Optional[float] = None
    #: Voice-activity detection: on for clips of at least :data:`VAD_MIN_SECONDS`; an engine
    #: without it ignores this.
    vad: bool = False


@dataclasses.dataclass(frozen=True)
class ReplyRequest:
    """What the reply to one transcription is to hold."""

    #: One of :data:`FORMATS`.
    response_format: str
    #: Each word with its times: asked for, and heard by a model that has them.
    words: bool = False
    #: What was to be said, for a model of sounds to compare with (D46). It never reaches decoding:
    #: what the model hears must not depend on what was expected.
    reference_text: str = ""
    #: The language decoded in; "" where that was left to the model.
    language: str = ""
    #: How long the recording is.
    seconds: float = 0.0


@dataclasses.dataclass(frozen=True)
class ScoringRequest:
    """The candidate transcripts, each scored whole, and the spoken language (None: the model
    detects it)."""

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


class Transcriber:
    def __init__(self, recogniser: "Recogniser") -> None:
        self.recogniser = recogniser
        #: Held while the model decodes: one request's working memory at a time (a live
        #: transcription's chunks take it too).
        self.lock = threading.Lock()

    def transcribe(self, form: MultipartForm) -> Any:
        """The reply to one ``POST /v1/audio/transcriptions``: a string for ``text``, else an
        object.

        Raises:
            RequestError: an empty file, an unknown format, a bad temperature, or audio it
                cannot decode.
        """
        response_format = form.get("response_format") or "json"
        if response_format not in FORMATS:
            raise RequestError(f"response_format must be one of {', '.join(FORMATS)}, not "
                               f"{response_format!r}")
        audio = self._audio(form)
        reference_text = form.get("reference_text")
        if len(reference_text) > MAX_REFERENCE_CHARS:
            raise RequestError(f"reference_text is longer than {MAX_REFERENCE_CHARS} "
                               "characters")
        samples = self.recogniser.decode(audio)
        seconds = len(samples) / SAMPLE_RATE
        request = self._request(form, seconds)
        with self.lock:
            found = self.recogniser.recognise(samples, request)
        return self.recogniser.reply(found, ReplyRequest(
            response_format, request.word_timestamps and self.recogniser.word_timestamps,
            reference_text, request.language or "", seconds))

    def score(self, form: MultipartForm) -> dict[str, Any]:
        """The reply to one ``POST /v1/audio/score`` (1.3): each candidate's score against the
        request's clip, in the order sent, and what else the engine says of it.

        Raises:
            RequestError: a model that cannot score, an empty file, no candidate or too many,
                an empty or too long candidate, a clip over :data:`MAX_SCORE_SECONDS`, or audio
                it cannot decode.
        """
        model_id = self.recogniser.model_id
        if not self.recogniser.scores:
            raise RequestError(f"the model {model_id!r} cannot score transcripts: only a "
                               "Whisper model or a sounds model can")
        audio = self._audio(form)
        request = self._scoring_request(form)
        samples = self.recogniser.decode(audio)
        seconds = len(samples) / SAMPLE_RATE
        if seconds > MAX_SCORE_SECONDS:
            raise RequestError(f"the clip is {seconds:.1f} s long: a score is computed on at "
                               f"most {MAX_SCORE_SECONDS:.0f} s")
        with self.lock:
            scores = self.recogniser.score(samples, request)
        return {"model": model_id, "language": scores.language, "duration": round(seconds, 2),
                **scores.more, "scores": [score.row() for score in scores.rows]}

    @staticmethod
    def _audio(form: MultipartForm) -> bytes:
        audio = form.files.get("file", b"")
        if not audio:
            raise RequestError("no audio file in the request (the form field 'file')")
        return audio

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
            language=self.recogniser.language_for(form.get("language")),
            initial_prompt=(form.get("prompt") or None) if self.recogniser.accepts_prompt
            else None, word_timestamps=words, temperature=temperature,
            # A detector drops very short speech: a one-letter answer would come back empty.
            vad=seconds >= VAD_MIN_SECONDS)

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
        return ScoringRequest(candidates, self.recogniser.language_for(form.get("language")))
