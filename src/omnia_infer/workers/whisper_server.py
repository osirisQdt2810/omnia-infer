"""A speech-recognition server speaking OpenAI's ``/v1/audio/transcriptions``, with word timings.

Run as its OWN process, like every engine: ending the process is what gives a model's memory
back, and the gateway's idle timer ends it. Started by the gateway already pinned to one device
(``CUDA_VISIBLE_DEVICES``; on a CPU every GPU hidden), so ``--device`` only says which kind:
``cuda`` or ``cpu``. The model loads as the process starts; ``/health`` answers 200 only once it
has, which is what the gateway waits for. A model that cannot load ends the process, its reason
in the model's log.

``POST /v1/audio/transcriptions`` takes OpenAI's multipart form: ``file``, ``model``,
``language``, ``prompt``, ``temperature``, ``response_format`` (``json``, ``text`` or
``verbose_json``) and ``timestamp_granularities[]`` (``word``, ``segment``); ``word_timestamps=
true`` asks for words too. It answers:

* ``json``: ``{"text", "language", "confidence", "model", "duration"}`` (only ``text`` is
  OpenAI's; the rest are added);
* ``text``: the text alone;
* ``verbose_json``: ``{"task", "language", "duration", "text", "segments": [{"id", "start",
  "end", "text", "avg_logprob", "no_speech_prob", "confidence"}], "model", "confidence"}``, and
  ``"words": [{"word", "start", "end", "probability"}]`` when words were asked for.

A clip under 1.5 s is decoded without voice-activity detection, which drops very short speech (a
single letter or digit). An English-only model (``*.en``) is always asked for English. Silence
is ``text: ""`` with a 200, not an error.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import math
import os
import sys
import threading
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from omnia_infer.forms import MAX_BODY_BYTES, FormError, MultipartForm, read_capped

#: Below this many seconds a clip is decoded without voice-activity detection.
VAD_MIN_SECONDS = 1.5
FORMATS = ("json", "text", "verbose_json")
#: What faster-whisper decodes audio to.
SAMPLE_RATE = 16000


class RequestError(ValueError):
    """A request this server refuses: its message goes back with a 400."""


def mean_confidence(logprobs: list[float]) -> Optional[float]:
    """Average per-segment probability (``exp(avg_logprob)``), or None with no segments."""
    if not logprobs:
        return None
    probabilities = [min(1.0, max(0.0, math.exp(value))) for value in logprobs]
    return round(sum(probabilities) / len(probabilities), 3)


def word_row(word: Any) -> dict[str, Any]:
    """One faster-whisper ``Word`` as a reply row (its text without the leading space)."""
    return {
        "word": str(word.word).strip(),
        "start": round(float(word.start), 2),
        "end": round(float(word.end), 2),
        "probability": round(min(1.0, max(0.0, float(word.probability))), 3),
    }


def segment_row(index: int, segment: Any) -> dict[str, Any]:
    """One faster-whisper ``Segment`` as OpenAI's ``verbose_json`` segment, with its own mean
    probability added."""
    logprob = float(segment.avg_logprob)
    return {
        "id": index,
        "seek": int(getattr(segment, "seek", 0)),
        "start": round(float(segment.start), 2),
        "end": round(float(segment.end), 2),
        "text": str(segment.text).strip(),
        "tokens": [int(t) for t in getattr(segment, "tokens", None) or ()],
        "temperature": float(getattr(segment, "temperature", 0.0) or 0.0),
        "avg_logprob": round(logprob, 4),
        "compression_ratio": round(float(getattr(segment, "compression_ratio", 0.0) or 0.0), 3),
        "no_speech_prob": round(float(getattr(segment, "no_speech_prob", 0.0)), 3),
        "confidence": mean_confidence([logprob]),
    }


#: The attribute :func:`patch_av_open` sets on its wrapper, so a second call can recognise it.
_AV_OPEN_COMPAT = "_omnia_metadata_errors_compat"


def patch_av_open(av: Any) -> None:
    """Let ``av.open`` take the ``metadata_errors`` keyword PyAV 19 dropped.

    faster-whisper's ``decode_audio`` opens every recording with ``av.open(...,
    metadata_errors="ignore")``; PyAV 19 removed that keyword, and every transcription failed
    with a TypeError. When PyAV refuses it, the call is retried without it; a PyAV that takes it
    gets the call unchanged, and any other TypeError propagates. Idempotent.
    """
    original = av.open
    if getattr(original, _AV_OPEN_COMPAT, False):
        return

    def open_compat(*args: Any, **kwargs: Any) -> Any:
        try:
            return original(*args, **kwargs)
        except TypeError as exc:
            if "metadata_errors" not in kwargs or "metadata_errors" not in str(exc):
                raise
            kwargs.pop("metadata_errors")
            return original(*args, **kwargs)

    setattr(open_compat, _AV_OPEN_COMPAT, True)
    av.open = open_compat


class WhisperWorker:
    """One Whisper model, loaded once, and the transcriptions it answers one at a time."""

    def __init__(self, model_dir: str, model_id: str, *, device: str = "cpu",
                 compute_type: str = "int8", cpu_threads: int = 0, beam_size: int = 5,
                 dll_dirs: tuple[str, ...] = ()) -> None:
        self.model_dir = model_dir
        self.model_id = model_id
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self.dll_dirs = dll_dirs
        self._model: Any = None
        #: Windows' handles for the CUDA libraries' folders, kept for the process's life.
        self._dll_handles: list[Any] = []
        #: One transcription at a time: one model's working memory, not one per request.
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def english_only(self) -> bool:
        return self.model_id.endswith(".en")

    def load(self) -> None:
        """Load the model (the CUDA libraries' folders first, on Windows)."""
        for folder in self.dll_dirs:
            if hasattr(os, "add_dll_directory") and os.path.isdir(folder):
                self._dll_handles.append(os.add_dll_directory(folder))
        import av
        from faster_whisper import WhisperModel

        patch_av_open(av)  # before any audio is decoded: faster-whisper looks it up per call
        self._model = WhisperModel(self.model_dir, device=self.device,
                                   compute_type=self.compute_type, cpu_threads=self.cpu_threads)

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
        granularities = form.all("timestamp_granularities[]") + form.all(
            "timestamp_granularities")
        words = "word" in granularities or form.get("word_timestamps").lower() in ("1", "true")
        options: dict[str, Any] = {"beam_size": self.beam_size, "word_timestamps": words,
                                   "language": "en" if self.english_only
                                   else (form.get("language") or None),
                                   "initial_prompt": form.get("prompt") or None}
        if form.get("temperature"):
            try:
                options["temperature"] = float(form.get("temperature"))
            except ValueError:
                raise RequestError("temperature must be a number") from None
        from faster_whisper import decode_audio

        try:
            samples = decode_audio(io.BytesIO(audio), sampling_rate=SAMPLE_RATE)
        except Exception as exc:  # noqa: BLE001 - PyAV raises many kinds for a bad file
            raise RequestError(f"the file is not audio this server can decode: {exc}") from None
        # Silero VAD drops very short speech: a one-letter answer would come back empty.
        options["vad_filter"] = len(samples) / SAMPLE_RATE >= VAD_MIN_SECONDS
        with self._lock:
            segments, info = self._model.transcribe(samples, **options)
            segments = list(segments)
        return response_format, self._reply(response_format, segments, info, words)

    def _reply(self, response_format: str, segments: list, info: Any, words: bool) -> Any:
        text = " ".join(part for part in (str(s.text).strip() for s in segments) if part)
        if response_format == "text":
            return text
        duration = getattr(info, "duration", None)
        reply: dict[str, Any] = {
            "text": text,
            "language": getattr(info, "language", "") or "",
            "confidence": mean_confidence([float(s.avg_logprob) for s in segments]),
            "model": self.model_id,
            "duration": round(float(duration), 2) if duration is not None else None,
        }
        if response_format == "verbose_json":
            reply = {"task": "transcribe", **reply,
                     "segments": [segment_row(i, s) for i, s in enumerate(segments)]}
            if words:
                reply["words"] = [word_row(w) for s in segments for w in (s.words or ())]
        return reply


def _error(status: int, message: str, kind: str = "invalid_request") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)



def create_app(worker: WhisperWorker) -> FastAPI:
    app = FastAPI(title="omnia speech engine", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health() -> JSONResponse:
        """200 once the model is loaded: what the gateway waits for before it sends a request."""
        if not worker.loaded:
            return JSONResponse({"ok": False, "loaded": False}, status_code=503)
        return JSONResponse({"ok": True, "loaded": True, "model": worker.model_id})

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request) -> Response:
        if not worker.loaded:
            return _error(503, "the speech model is still loading", "loading")
        body = await read_capped(request)
        if body is None:
            return _error(413, f"the request is over {MAX_BODY_BYTES // (1024 * 1024)} MB",
                          "too_large")
        try:
            form = await asyncio.to_thread(MultipartForm.parse,
                                           request.headers.get("content-type", ""), body)
            response_format, reply = await asyncio.to_thread(worker.transcribe, form)
        except (FormError, RequestError) as exc:
            return _error(400, str(exc))
        except Exception as exc:  # noqa: BLE001 - boundary: one clear message, never a traceback
            return _error(500, f"transcription failed: {type(exc).__name__}: {exc}",
                          "engine_error")
        if response_format == "text":
            return PlainTextResponse(reply)
        return JSONResponse(reply)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="omnia speech engine")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--dll-dir", action="append", default=[],
                        help="a folder of CUDA libraries to load (Windows)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    worker = WhisperWorker(args.model_dir, args.model_id, device=args.device,
                           compute_type=args.compute_type, cpu_threads=args.cpu_threads,
                           beam_size=args.beam_size, dll_dirs=tuple(args.dll_dir))

    def load() -> None:
        try:
            worker.load()
            print(f"[{args.model_id}] loaded on {args.device} ({args.compute_type})", flush=True)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the model's log
            print(f"[{args.model_id}] could not load: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            os._exit(1)

    # Loaded beside the server, so /health answers (503) while it loads.
    threading.Thread(target=load, name="load-model", daemon=True).start()
    uvicorn.run(create_app(worker), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
