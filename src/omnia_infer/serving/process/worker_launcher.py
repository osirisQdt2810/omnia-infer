"""``WorkerLauncher``: turns a :class:`~omnia_infer.engines.worker_launch.WorkerLaunch` into a
running child process — the one seam ``Worker`` starts through (Strategy, DIP; a future
``RemoteWorkerLauncher`` attaches to another machine's worker over HTTP instead, §4)."""

from __future__ import annotations

from typing import IO, ClassVar, Protocol

from omnia_infer.engines.worker_launch import WorkerLaunch
from omnia_infer.serving.process.trees import ProcessTree


class WorkerLauncher(Protocol):
    def start(self, launch: WorkerLaunch, *, env: dict, log: IO[bytes]) -> ProcessTree: ...


class LocalProcessLauncher:
    """Starts a :class:`WorkerLaunch` as a child process on this machine."""

    process_tree: ClassVar[type[ProcessTree]] = ProcessTree.for_platform()

    def start(self, launch: WorkerLaunch, *, env: dict, log: IO[bytes]) -> ProcessTree:
        return self.process_tree.launch(list(launch.argv), env=env, stdout=log, stderr=log)
