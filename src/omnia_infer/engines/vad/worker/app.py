"""``python -m omnia_infer.engines.vad.worker``: the voice-activity worker's process (1.7, D52).

Speaks ``POST /v1/audio/activity`` (one multipart call per chunk of a live recording,
:class:`~omnia_infer.engines.vad.worker.sessions.ActivitySessions`) over the stdlib
:class:`~omnia_infer.engines.worker.server.WorkerServer`; ``GET /health`` answers 200 once the
detector has loaded. ``--detector`` picks it (``OMNIA_INFER_VAD_DETECTOR``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

from omnia_infer.core.multipart_form import FormError, MultipartForm
from omnia_infer.engines.vad.worker.detector import AUTO, choices, detector_for
from omnia_infer.engines.vad.worker.sessions import ActivitySessions, RequestError
from omnia_infer.engines.worker.server import RequestError as WorkerRequestError
from omnia_infer.engines.worker.server import WorkerArgs, WorkerServer, retitle

#: The one route the worker answers.
ROUTE = "/v1/audio/activity"


class ActivityApp:
    """The worker's HTTP front: ``POST /v1/audio/activity`` to the :class:`ActivitySessions`."""

    def __init__(self, sessions: ActivitySessions) -> None:
        self.sessions = sessions

    def ready(self) -> bool:
        return self.sessions.detector.loaded

    def handle(self, method: str, path: str, headers: dict, body: bytes
              ) -> tuple[int, bytes, str]:
        if method != "POST" or path.rstrip("/") != ROUTE:
            raise WorkerRequestError(f"no route for {method} {path}")
        if not self.ready():
            raise WorkerRequestError("the voice-activity model is still loading")
        content_type = next((v for k, v in headers.items() if k.lower() == "content-type"), "")
        try:
            reply = self.sessions.handle(MultipartForm.parse(content_type, body))
        except (FormError, RequestError) as exc:
            raise WorkerRequestError(str(exc)) from exc
        return 200, json.dumps(reply).encode("utf-8"), "application/json"


def parse_args(argv: "list[str] | None" = None) -> argparse.Namespace:
    parser = WorkerArgs.parser("omnia-infer voice-activity worker")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--detector", default=AUTO, choices=choices(),
                        help="which detector listens (OMNIA_INFER_VAD_DETECTOR)")
    return parser.parse_args(argv)


def main(argv: "list[str] | None" = None) -> None:
    retitle("omnia-infer: voice activity")
    namespace = parse_args(argv)
    args = WorkerArgs.from_namespace(namespace)
    detector = detector_for(namespace.detector, Path(namespace.model_dir))

    def load() -> None:
        try:
            detector.load()
            print(f"[{namespace.model_id}] loaded ({detector.name})", flush=True)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the model's log
            print(f"[{namespace.model_id}] could not load: {type(exc).__name__}: {exc}",
                 file=sys.stderr, flush=True)
            os._exit(1)

    threading.Thread(target=load, name="load-model", daemon=True).start()
    WorkerServer(ActivityApp(ActivitySessions(namespace.model_id, detector)),
                 args).serve_forever()
