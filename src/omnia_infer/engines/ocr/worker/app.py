"""``python -m omnia_infer.engines.ocr.worker``: the text-recognition worker's process (1.6, D51).

Speaks ``POST /v1/ocr`` (a multipart form: a page's image or a PDF) over the stdlib
:class:`~omnia_infer.engines.worker.server.WorkerServer`; ``GET /health`` answers 200 once the reader
has loaded. ``--reader`` picks the reader (``OMNIA_INFER_OCR_READER``): ``auto`` (the native
one where this machine has one, Apple's Vision on macOS, else PP-OCRv6 on ONNX Runtime),
``native`` or ``model``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

from omnia_infer.core.multipart_form import FormError, MultipartForm
from omnia_infer.engines.ocr.worker.readers.base import CHOICES, ReaderSelector
from omnia_infer.engines.ocr.worker.reading import OcrRequest, OcrWorker, RequestError
from omnia_infer.engines.worker.server import RequestError as WorkerRequestError
from omnia_infer.engines.worker.server import WorkerArgs, WorkerServer, retitle

#: The one route the worker answers.
ROUTE = "/v1/ocr"


class OcrApp:
    """The worker's HTTP front: ``POST /v1/ocr`` to the :class:`OcrWorker`."""

    def __init__(self, worker: OcrWorker) -> None:
        self.worker = worker

    def ready(self) -> bool:
        return self.worker.loaded

    def handle(self, method: str, path: str, headers: dict, body: bytes
              ) -> tuple[int, bytes, str]:
        if method != "POST" or path.rstrip("/") != ROUTE:
            raise WorkerRequestError(f"no route for {method} {path}")
        if not self.worker.loaded:
            raise WorkerRequestError("the text-recognition model is still loading")
        content_type = next((v for k, v in headers.items() if k.lower() == "content-type"), "")
        try:
            reply = self.worker.read(OcrRequest.from_form(MultipartForm.parse(content_type,
                                                                              body)))
        except (FormError, RequestError) as exc:
            raise WorkerRequestError(str(exc)) from exc
        return 200, json.dumps(reply).encode("utf-8"), "application/json"


def parse_args(argv: "list[str] | None" = None) -> argparse.Namespace:
    parser = WorkerArgs.parser("omnia-infer text-recognition worker")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--reader", default="auto", choices=CHOICES,
                        help="which reader reads the pages (OMNIA_INFER_OCR_READER)")
    return parser.parse_args(argv)


def main(argv: "list[str] | None" = None) -> None:
    retitle("omnia-infer: ocr")
    namespace = parse_args(argv)
    args = WorkerArgs.from_namespace(namespace)
    reader = ReaderSelector(namespace.reader, Path(namespace.model_dir)).select()
    worker = OcrWorker(namespace.model_id, reader)

    def load() -> None:
        try:
            worker.load()
            print(f"[{namespace.model_id}] loaded ({reader.name})", flush=True)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the model's log
            print(f"[{namespace.model_id}] could not load: {type(exc).__name__}: {exc}",
                 file=sys.stderr, flush=True)
            os._exit(1)

    threading.Thread(target=load, name="load-model", daemon=True).start()
    WorkerServer(OcrApp(worker), args).serve_forever()
