"""The speech-recognition model behind the worker, loaded once: the request side, apart from
the recogniser that runs the model.

    PyAvCompat               faster-whisper's ``av.open`` call on PyAV 19
    RequestError             a request this worker refuses
    RecognitionRequest       what one request asks of a recogniser
    Recogniser               the protocol a backend implements (load, decode, recognise)
    FasterWhisperRecogniser  faster-whisper on CTranslate2 (CPU, CUDA)
    WhisperWorker            one model, loaded once, one transcription at a time
"""

from __future__ import annotations

import dataclasses
import io
import os
import threading
from typing import Any, Optional, Protocol

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.workers.stt.transcript_rows import TranscriptRows


class PyAvCompat:
    """Lets ``av.open`` take the ``metadata_errors`` keyword PyAV 19 dropped."""

    #: The attribute :meth:`patch` sets on its wrapper, so a second call can recognise it.
    MARKER = "_omnia_metadata_errors_compat"

    @classmethod
    def patch(cls, av: Any) -> None:
        """Wrap ``av.open`` so a refused ``metadata_errors`` keyword is retried without it.

        faster-whisper's ``decode_audio`` opens every recording with ``av.open(...,
        metadata_errors="ignore")``; PyAV 19 removed that keyword, and every transcription failed
        with a TypeError. When PyAV refuses it, the call is retried without it; a PyAV that takes
        it gets the call unchanged, and any other TypeError propagates. Idempotent.
        """
        original = av.open
        if getattr(original, cls.MARKER, False):
            return

        def open_compat(*args: Any, **kwargs: Any) -> Any:
            try:
                return original(*args, **kwargs)
            except TypeError as exc:
                if "metadata_errors" not in kwargs or "metadata_errors" not in str(exc):
                    raise
                kwargs.pop("metadata_errors")
                return original(*args, **kwargs)

        setattr(open_compat, cls.MARKER, True)
        av.open = open_compat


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


class Recogniser(Protocol):
    """One backend running one Whisper model: loads it, decodes audio, transcribes."""

    @property
    def loaded(self) -> bool: ...

    def load(self) -> None:
        """Load the model; raises whatever the backend raises when it cannot."""

    def describe(self) -> str:
        """Where and how it runs, for the "loaded on ..." line (``cpu (int8)``)."""

    def decode(self, audio: bytes) -> Any:
        """``audio`` as 16 kHz mono float32 samples.

        Raises:
            RequestError: audio it cannot decode.
        """

    def recognise(self, samples: Any, request: RecognitionRequest) -> tuple[list[Any], Any]:
        """``(segments, info)``: segments carrying faster-whisper's ``Segment`` attributes,
        info its ``.language`` and ``.duration``."""


class FasterWhisperRecogniser:
    """faster-whisper on CTranslate2: Whisper on a CPU (int8), or on CUDA."""

    def __init__(self, model_dir: str, *, device: str = "cpu", compute_type: str = "int8",
                 cpu_threads: int = 0, beam_size: int = 5,
                 dll_dirs: tuple[str, ...] = ()) -> None:
        self.model_dir = model_dir
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self.dll_dirs = dll_dirs
        self._model: Any = None
        #: Windows' handles for the CUDA libraries' folders, kept for the process's life.
        self._dll_handles: list[Any] = []

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model (the CUDA libraries' folders first, on Windows)."""
        for folder in self.dll_dirs:
            if hasattr(os, "add_dll_directory") and os.path.isdir(folder):
                self._dll_handles.append(os.add_dll_directory(folder))
        import av
        from faster_whisper import WhisperModel

        PyAvCompat.patch(av)  # before any audio is decoded: faster-whisper looks it up per call
        self._model = WhisperModel(self.model_dir, device=self.device,
                                   compute_type=self.compute_type, cpu_threads=self.cpu_threads)

    def describe(self) -> str:
        return f"{self.device} ({self.compute_type})"

    def decode(self, audio: bytes) -> Any:
        from faster_whisper import decode_audio

        try:
            return decode_audio(io.BytesIO(audio), sampling_rate=SAMPLE_RATE)
        except Exception as exc:  # noqa: BLE001 - PyAV raises many kinds for a bad file
            raise RequestError(f"the file is not audio this server can decode: {exc}") from None

    def recognise(self, samples: Any, request: RecognitionRequest) -> tuple[list[Any], Any]:
        options: dict[str, Any] = {"beam_size": self.beam_size,
                                   "word_timestamps": request.word_timestamps,
                                   "language": request.language,
                                   "initial_prompt": request.initial_prompt,
                                   "vad_filter": request.vad}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        segments, info = self._model.transcribe(samples, **options)
        return list(segments), info


class WhisperWorker:
    """One Whisper model, loaded once, and the transcriptions it answers one at a time."""

    def __init__(self, model_id: str, recogniser: Recogniser) -> None:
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
            segments, info = self.recogniser.recognise(samples, request)
        return response_format, self._reply(response_format, segments, info,
                                            request.word_timestamps)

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
                [float(s.avg_logprob) for s in segments]),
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
