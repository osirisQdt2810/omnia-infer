"""The speech model behind the worker, loaded once: the request side, apart from the recogniser
that runs the model.

    RequestError        a request this worker refuses
    RecognitionRequest  what one request asks of a recogniser
    SpeechWorker        one model, loaded once, one transcription at a time; for a phoneme
                        recogniser also the reference text's phonemes (D46)
"""

from __future__ import annotations

import dataclasses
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
#: The longest ``reference_text`` a request may send (characters).
MAX_REFERENCE_CHARS = 1000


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
