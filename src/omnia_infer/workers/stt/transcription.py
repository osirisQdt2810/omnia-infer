"""The speech model behind the worker, loaded once: the request side, apart from the recogniser
that runs the model.

    RequestError        a request this worker refuses
    RecognitionRequest  what one request asks of a recogniser
    SpeechWorker        one model, loaded once, one transcription at a time
"""

from __future__ import annotations

import dataclasses
import threading
from typing import TYPE_CHECKING, Any, Optional

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.workers.stt.transcript_rows import TranscriptRows

if TYPE_CHECKING:
    from omnia_infer.workers.stt.recognisers import Recogniser

#: Below this many seconds a clip is decoded without voice-activity detection.
VAD_MIN_SECONDS = 1.5
FORMATS = ("json", "text", "verbose_json")
#: What every recogniser decodes audio to: 16 kHz mono.
SAMPLE_RATE = 16000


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
    """One speech model, loaded once, and the transcriptions it answers one at a time."""

    def __init__(self, model_id: str, recogniser: "Recogniser") -> None:
        self.model_id = model_id
        self.recogniser = recogniser
        #: One transcription at a time: one model's working memory, not one per request.
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.recogniser.loaded

    @property
    def english_only(self) -> bool:
        return self.model_id.endswith(".en")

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
        samples = self.recogniser.decode(audio)
        request = self._request(form, len(samples) / SAMPLE_RATE)
        with self._lock:
            recognition = self.recogniser.recognise(samples, request)
        return response_format, self._reply(response_format, list(recognition.segments),
                                            recognition.info, request.word_timestamps)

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
            language="en" if self.english_only else (form.get("language") or None),
            initial_prompt=form.get("prompt") or None, word_timestamps=words,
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
