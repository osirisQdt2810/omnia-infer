"""``python -m omnia_infer.workers.stt``: the speech-recognition worker's process.

Speaks ``POST /v1/audio/transcriptions`` (OpenAI's multipart form) over the stdlib
:class:`~omnia_infer.workers.server.WorkerServer`; ``GET /health`` answers 200 once the model has
loaded. Ported from 0.5's ``workers/whisper_server.py``, now carrying no FastAPI/uvicorn (an
engine's own venv does not install the gateway's dependencies, §2.2). ``--engine`` picks the
recogniser from a builder table: ``faster_whisper`` (the default; CPU, CUDA) or ``mlx_whisper``
(Apple silicon's GPU, 0.20).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from typing import Callable

from omnia_infer.core.multipart_form import FormError, MultipartForm
from omnia_infer.workers.server import RequestError as WorkerRequestError
from omnia_infer.workers.server import WorkerArgs, WorkerServer, retitle
from omnia_infer.workers.stt.metal import MlxRecogniser
from omnia_infer.workers.stt.whisper import (
    FasterWhisperRecogniser,
    Recogniser,
    RequestError,
    WhisperWorker,
)


def _header(headers: dict, name: str) -> str:
    """A header's value, matched case-insensitively: ``headers`` reaches a worker as a plain
    ``dict`` (never ``http.client.HTTPMessage``'s own case-insensitive lookup), with whatever
    case the gateway forwarded it in (lowercase, ASGI-style)."""
    name = name.lower()
    return next((v for k, v in headers.items() if k.lower() == name), "")


class WhisperApp:
    def __init__(self, worker: WhisperWorker) -> None:
        self.worker = worker

    def ready(self) -> bool:
        return self.worker.loaded

    def handle(self, method: str, path: str, headers: dict, body: bytes
              ) -> tuple[int, bytes, str]:
        if method != "POST" or path.rstrip("/") != "/v1/audio/transcriptions":
            raise WorkerRequestError(f"no route for {method} {path}")
        if not self.worker.loaded:
            raise WorkerRequestError("the speech model is still loading")
        try:
            form = MultipartForm.parse(_header(headers, "Content-Type"), body)
            response_format, reply = self.worker.transcribe(form)
        except (FormError, RequestError) as exc:
            raise WorkerRequestError(str(exc)) from exc
        if response_format == "text":
            return 200, str(reply).encode("utf-8"), "text/plain; charset=utf-8"
        return 200, json.dumps(reply).encode("utf-8"), "application/json"


def _faster_whisper(namespace: argparse.Namespace) -> Recogniser:
    return FasterWhisperRecogniser(namespace.model_dir, device=namespace.device,
                                   compute_type=namespace.compute_type,
                                   cpu_threads=namespace.cpu_threads,
                                   beam_size=namespace.beam_size,
                                   dll_dirs=tuple(namespace.dll_dir))


def _mlx_whisper(namespace: argparse.Namespace) -> Recogniser:
    return MlxRecogniser(namespace.model_dir, cache_limit_mib=namespace.cache_limit_mib)


#: ``--engine`` -> the recogniser it runs: one builder per backend, never a switch.
_RECOGNISERS: dict[str, Callable[[argparse.Namespace], Recogniser]] = {
    "faster_whisper": _faster_whisper,
    "mlx_whisper": _mlx_whisper,
}


def parse_args(argv: "list[str] | None" = None) -> argparse.Namespace:
    """The speech worker's command line (``--engine`` picks the recogniser)."""
    parser = WorkerArgs.parser("omnia-infer speech worker")
    parser.add_argument("--engine", default="faster_whisper", choices=tuple(_RECOGNISERS))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--dll-dir", action="append", default=[],
                        help="a folder of CUDA libraries to load (Windows)")
    parser.add_argument("--cache-limit-mib", type=int, default=256,
                        help="mlx_whisper: the most MiB MLX keeps cached beyond what it uses")
    return parser.parse_args(argv)


def recogniser_for(namespace: argparse.Namespace) -> Recogniser:
    """The recogniser ``--engine`` names, built from the rest of the command line."""
    return _RECOGNISERS[namespace.engine](namespace)


def main(argv: "list[str] | None" = None) -> None:
    retitle("omnia-infer: speech")
    namespace = parse_args(argv)
    args = WorkerArgs.from_namespace(namespace)
    recogniser = recogniser_for(namespace)
    worker = WhisperWorker(namespace.model_id, recogniser)

    def load() -> None:
        try:
            worker.load()
            print(f"[{namespace.model_id}] loaded on {recogniser.describe()}", flush=True)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the model's log
            print(f"[{namespace.model_id}] could not load: {type(exc).__name__}: {exc}",
                 file=sys.stderr, flush=True)
            os._exit(1)

    threading.Thread(target=load, name="load-model", daemon=True).start()
    WorkerServer(WhisperApp(worker), args).serve_forever()
