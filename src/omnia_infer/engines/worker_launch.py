"""``WorkerLaunch``: what to run for one replica — an engine's whole answer to ``launch()``."""

from __future__ import annotations

import dataclasses
from typing import Mapping


@dataclasses.dataclass(frozen=True)
class WorkerLaunch:
    argv: tuple[str, ...]
    env: Mapping[str, str] = dataclasses.field(default_factory=dict)
    health_path: str = "/health"
    ready_timeout_seconds: float = 900.0
    #: How many requests one replica of this launch takes at once (the engine's default; a
    #: model may override it, ``serving/request_queue.py``).
    concurrency: int = 1
    #: Folders of runtime libraries the launched process loads that are not beside it (Windows'
    #: CUDA runtime, ``LibraryPath``).
    library_dirs: tuple[str, ...] = ()
