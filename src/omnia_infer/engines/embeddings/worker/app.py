"""``python -m omnia_infer.engines.embeddings.worker``: the embeddings worker's process."""

from __future__ import annotations

import json
import os
import sys
import threading

from omnia_infer.engines.embeddings.backends.sentence_onnx.worker.sentence import (
    RequestError,
    SentenceWorker,
)
from omnia_infer.engines.worker.server import RequestError as WorkerRequestError
from omnia_infer.engines.worker.server import WorkerArgs, WorkerServer, retitle


class EmbeddingsApp:
    def __init__(self, worker: SentenceWorker, model_id: str) -> None:
        self.worker = worker
        self.model_id = model_id

    def ready(self) -> bool:
        return self.worker.loaded

    def handle(self, method: str, path: str, headers: dict, body: bytes
              ) -> tuple[int, bytes, str]:
        if method != "POST" or path.rstrip("/") != "/v1/embeddings":
            raise WorkerRequestError(f"no route for {method} {path}")
        if not self.worker.loaded:
            raise WorkerRequestError("the model is still loading")
        try:
            request = json.loads(body or b"{}")
        except ValueError as exc:
            raise WorkerRequestError("the request body must be JSON") from exc
        if not isinstance(request, dict):
            raise WorkerRequestError("the request body must be a JSON object")
        texts = request.get("input")
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise WorkerRequestError("input must be a string or a list of strings")
        try:
            vectors = self.worker.embed(texts)
        except RequestError as exc:
            raise WorkerRequestError(str(exc)) from exc
        payload = {"object": "list", "model": self.model_id,
                  "data": [{"index": i, "embedding": v, "object": "embedding"}
                          for i, v in enumerate(vectors)]}
        return 200, json.dumps(payload).encode("utf-8"), "application/json"


def main() -> None:
    retitle("omnia-infer: embeddings")
    parser = WorkerArgs.parser("omnia-infer embeddings worker")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-id", required=True)
    namespace = parser.parse_args()
    args = WorkerArgs.from_namespace(namespace)
    worker = SentenceWorker(namespace.model_dir)

    def load() -> None:
        try:
            worker.load()
            print(f"[{namespace.model_id}] loaded", flush=True)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the model's log
            print(f"[{namespace.model_id}] could not load: {type(exc).__name__}: {exc}",
                 file=sys.stderr, flush=True)
            os._exit(1)

    threading.Thread(target=load, name="load-model", daemon=True).start()
    WorkerServer(EmbeddingsApp(worker, namespace.model_id), args).serve_forever()
