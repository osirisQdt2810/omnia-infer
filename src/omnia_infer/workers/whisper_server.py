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
is ``text: ""`` with a 200, not an error. The model itself is
:class:`~omnia_infer.workers.speech.WhisperWorker`; this module is the process around it.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import threading

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from omnia_infer.forms import MAX_BODY_BYTES, CappedBody, FormError, MultipartForm
from omnia_infer.workers.speech import RequestError, WhisperWorker


class WhisperServer:
    """The HTTP front of one :class:`WhisperWorker`: its health, and its transcriptions."""

    def __init__(self, worker: WhisperWorker) -> None:
        self.worker = worker

    def app(self) -> FastAPI:
        app = FastAPI(title="omnia speech engine", docs_url=None, redoc_url=None,
                      openapi_url=None)
        app.add_api_route("/health", self.health, methods=["GET"])
        app.add_api_route("/v1/audio/transcriptions", self.transcriptions, methods=["POST"])
        return app

    async def health(self) -> JSONResponse:
        """200 once the model is loaded: what the gateway waits for before it sends a request."""
        if not self.worker.loaded:
            return JSONResponse({"ok": False, "loaded": False}, status_code=503)
        return JSONResponse({"ok": True, "loaded": True, "model": self.worker.model_id})

    async def transcriptions(self, request: Request) -> Response:
        worker = self.worker
        if not worker.loaded:
            return self._error(503, "the speech model is still loading", "loading")
        body = await CappedBody().read(request)
        if body is None:
            return self._error(413, f"the request is over {MAX_BODY_BYTES // (1024 * 1024)} MB",
                               "too_large")
        try:
            form = await asyncio.to_thread(MultipartForm.parse,
                                           request.headers.get("content-type", ""), body)
            response_format, reply = await asyncio.to_thread(worker.transcribe, form)
        except (FormError, RequestError) as exc:
            return self._error(400, str(exc))
        except Exception as exc:  # noqa: BLE001 - boundary: one clear message, never a traceback
            return self._error(500, f"transcription failed: {type(exc).__name__}: {exc}",
                               "engine_error")
        if response_format == "text":
            return PlainTextResponse(reply)
        return JSONResponse(reply)

    @staticmethod
    def _error(status: int, message: str, kind: str = "invalid_request") -> JSONResponse:
        return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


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
    uvicorn.run(WhisperServer(worker).app(), host=args.host, port=args.port,
                log_level="info")


if __name__ == "__main__":
    main()
