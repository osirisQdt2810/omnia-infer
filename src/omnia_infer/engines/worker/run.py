"""An engine's process: the command line, the model loaded in the background, the server."""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.server import WorkerArgs, WorkerServer, retitle


def worker_class(path: str) -> type[EngineWorker]:
    """``<module>:<Class>``, imported: only this engine's own code is."""
    module, _, name = path.partition(":")
    return getattr(importlib.import_module(module), name)


def read_settings(cls: type[EngineWorker], told: Mapping[str, Any], model_dir: Path) -> Any:
    """``told`` as ``cls``'s ``Settings``. An option ``model`` names the weights; no path is told,
    so here it is the folder they are in."""
    if any(field.name == "model" for field in dataclasses.fields(cls.Settings)):
        told = {**told, "model": str(model_dir)}
    return cls.Settings(**told)


def load_in_background(worker: EngineWorker,
                       exit_now: Callable[[int], None] = os._exit) -> threading.Thread:
    """Load on a thread of its own, so ``/health`` answers meanwhile; a model that cannot load
    says why in its log and ends the process."""

    def load() -> None:
        try:
            worker.load()
            worker.loaded = True
            print(f"[{worker.model_id}] loaded ({worker.describe()})", flush=True)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the model's log
            print(f"[{worker.model_id}] could not load: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            exit_now(1)

    thread = threading.Thread(target=load, name="load-model", daemon=True)
    thread.start()
    return thread


def main(argv: Optional[list[str]] = None) -> None:
    parser = WorkerArgs.parser("an omnia-infer engine")
    parser.add_argument("worker", type=worker_class, metavar="module:Class")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--settings", type=json.loads, default={}, metavar="JSON")
    given = parser.parse_args(argv)
    cls: type[EngineWorker] = given.worker
    retitle(cls.title)
    worker = cls(given.model_id, given.model_dir,
                 read_settings(cls, given.settings, given.model_dir))
    load_in_background(worker)
    WorkerServer(worker.api(), WorkerArgs.from_namespace(given)).serve_forever()
