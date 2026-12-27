"""``python -m omnia_infer.engines.stt.worker``: the speech-recognition worker's process.

Speaks ``POST /v1/audio/transcriptions`` (OpenAI's multipart form) and ``POST /v1/audio/score``
(1.3: candidate transcripts scored against one clip by a Whisper model; 1.4: by their phonemes,
a phoneme model) over the stdlib
:class:`~omnia_infer.engines.worker.server.WorkerServer`; ``GET /health`` answers 200 once the
model has loaded. Ported from 0.5's ``workers/whisper_server.py``, now carrying no FastAPI/uvicorn
(an engine's own venv does not install the gateway's dependencies, §2.2). ``--engine`` picks the
recogniser from :data:`~omnia_infer.engines.stt.worker.RECOGNISERS` (D45): ``faster_whisper`` (the
default; CPU, CUDA), ``mlx_whisper`` (Apple silicon's GPU, 0.20), ``parakeet_mlx``,
``sherpa_onnx`` and ``wav2vec2_onnx`` (1.2), each built by its own ``from_args``;
``--additional-config`` carries the model's tables, ``--language`` forces the spoken language, and
``--g2p`` picks a phoneme recogniser's reference G2P (D46). 1.5 (D50) adds ``POST
/v1/audio/stream``, a live transcription's calls (:class:`~omnia_infer.engines.stt.worker.
stream_sessions.StreamSessions`), with ``--streaming`` picking its decoder.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import threading
from pathlib import Path

from omnia_infer.core.multipart_form import FormError, MultipartForm
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes import (
    Phonemizer,
    PhonemizerSelector,
)
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.selector import (
    CHOICES as G2P_CHOICES,
)
from omnia_infer.engines.stt.worker.base import RECOGNISERS, Recogniser
from omnia_infer.engines.stt.worker.streaming.base import CHOICES as STREAMING_CHOICES
from omnia_infer.engines.stt.worker.streaming.sessions import StreamSessions
from omnia_infer.engines.stt.worker.transcription import RequestError, SpeechWorker
from omnia_infer.engines.worker.server import RequestError as WorkerRequestError
from omnia_infer.engines.worker.server import WorkerArgs, WorkerServer, retitle


def _header(headers: dict, name: str) -> str:
    """A header's value, matched case-insensitively: ``headers`` reaches a worker as a plain
    ``dict`` (never ``http.client.HTTPMessage``'s own case-insensitive lookup), with whatever
    case the gateway forwarded it in (lowercase, ASGI-style)."""
    name = name.lower()
    return next((v for k, v in headers.items() if k.lower() == name), "")


#: The routes the worker answers, each to the :class:`SpeechWorker` method of the same job.
TRANSCRIBE = "/v1/audio/transcriptions"
SCORE = "/v1/audio/score"
STREAM = "/v1/audio/stream"


class SpeechApp:
    """The worker's HTTP front: ``POST /v1/audio/transcriptions`` and ``POST /v1/audio/score``
    to the :class:`SpeechWorker`, ``POST /v1/audio/stream`` to its :class:`StreamSessions`."""

    def __init__(self, worker: SpeechWorker, sessions: "StreamSessions | None" = None) -> None:
        self.worker = worker
        self.sessions = sessions or StreamSessions(worker)

    def ready(self) -> bool:
        return self.worker.loaded

    def handle(self, method: str, path: str, headers: dict, body: bytes
              ) -> tuple[int, bytes, str]:
        route = path.rstrip("/")
        if method != "POST" or route not in (TRANSCRIBE, SCORE, STREAM):
            raise WorkerRequestError(f"no route for {method} {path}")
        if not self.worker.loaded:
            raise WorkerRequestError("the speech model is still loading")
        try:
            form = MultipartForm.parse(_header(headers, "Content-Type"), body)
            if route == STREAM:
                response_format, reply = "json", self.sessions.handle(form)
            elif route == SCORE:
                response_format, reply = "json", self.worker.score(form)
            else:
                response_format, reply = self.worker.transcribe(form)
        except (FormError, RequestError) as exc:
            raise WorkerRequestError(str(exc)) from exc
        if response_format == "text":
            return 200, str(reply).encode("utf-8"), "text/plain; charset=utf-8"
        return 200, json.dumps(reply).encode("utf-8"), "application/json"


def _known(name: str) -> str:
    """``--engine``'s value, its recogniser registered: found by its folder."""
    if name not in RECOGNISERS:
        try:
            importlib.import_module(f"omnia_infer.engines.stt.backends.{name}.worker")
        except ModuleNotFoundError:
            raise argparse.ArgumentTypeError(f"no speech engine {name!r}") from None
    return name


def parse_args(argv: "list[str] | None" = None) -> argparse.Namespace:
    """The speech worker's command line (``--engine`` picks the recogniser)."""
    parser = WorkerArgs.parser("omnia-infer speech worker")
    parser.add_argument("--engine", default="faster_whisper", type=_known)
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
    parser.add_argument("--additional-config", default="",
                        help="the model's additional_config: a JSON object of tables, each "
                             "read by the recogniser it names (stt.<engine>)")
    parser.add_argument("--language", default="",
                        help="the spoken language, forced (an English-only model)")
    parser.add_argument("--g2p", default="auto", choices=G2P_CHOICES,
                        help="a phoneme recogniser's reference G2P (OMNIA_INFER_G2P)")
    parser.add_argument("--streaming", default="auto", choices=STREAMING_CHOICES,
                        help="a live transcription's decoder (OMNIA_INFER_STT_STREAMING)")
    return parser.parse_args(argv)


def recogniser_for(namespace: argparse.Namespace) -> Recogniser:
    """The recogniser ``--engine`` names, built from the rest of the command line."""
    return RECOGNISERS[namespace.engine].from_args(namespace)


def phonemizer_for(namespace: argparse.Namespace, recogniser: Recogniser
                   ) -> "Phonemizer | None":
    """The reference G2P a phoneme recogniser's replies use (``--g2p``; the CMU dictionary in
    the weights' ``g2p/`` folder); None for a word recogniser."""
    if recogniser.output != "phonemes":
        return None
    return PhonemizerSelector(namespace.g2p, Path(namespace.model_dir) / "g2p",
                              getattr(recogniser, "g2p_voices", None)).select()


def main(argv: "list[str] | None" = None) -> None:
    retitle("omnia-infer: speech")
    namespace = parse_args(argv)
    args = WorkerArgs.from_namespace(namespace)
    recogniser = recogniser_for(namespace)
    worker = SpeechWorker(namespace.model_id, recogniser,
                          phonemizer_for(namespace, recogniser), namespace.language)

    def load() -> None:
        try:
            worker.load()
            print(f"[{namespace.model_id}] loaded on {recogniser.describe()}", flush=True)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the model's log
            print(f"[{namespace.model_id}] could not load: {type(exc).__name__}: {exc}",
                 file=sys.stderr, flush=True)
            os._exit(1)

    threading.Thread(target=load, name="load-model", daemon=True).start()
    WorkerServer(SpeechApp(worker, StreamSessions(worker, namespace.streaming)),
                 args).serve_forever()
