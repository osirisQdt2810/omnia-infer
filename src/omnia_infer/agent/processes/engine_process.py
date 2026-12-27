"""``EngineProcess``: one run of an engine on this machine, from its launch until nothing of it is
left.

    ProcessHost     starts one for each order; what it prints goes to its model's log
    EngineProcess   its process tree, whether it serves, and why it did not start
    WorkerLauncher  what turns its command line into processes (``LocalProcessLauncher``)
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from pathlib import Path
from typing import IO, TYPE_CHECKING, ClassVar, Optional, Protocol

import httpx

from omnia_infer.core.contracts.admission.refusals import InsufficientMemory
from omnia_infer.core.contracts.agent.node import PortTaken, ReplicaStartFailed
from omnia_infer.core.contracts.agent.supervising import ReplicaRun
from omnia_infer.core.process.base import ProcessTree
from omnia_infer.core.process.library_path import LibraryPath
from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.core.process.output import RunLog

if TYPE_CHECKING:
    from omnia_infer.core.contracts.agent.messages import LoadOrder
    from omnia_infer.core.contracts.engine.launch import WorkerLaunch


class WorkerLauncher(Protocol):
    def start(self, launch: "WorkerLaunch", *, env: dict[str, str],
              log: IO[bytes]) -> ProcessTree: ...


class LocalProcessLauncher:
    process_tree: ClassVar[type[ProcessTree]] = ProcessTree.for_platform()

    def start(self, launch: "WorkerLaunch", *, env: dict[str, str],
              log: IO[bytes]) -> ProcessTree:
        return self.process_tree.launch(list(launch.argv), env=env, stdout=log, stderr=log)


class EngineProcess(ReplicaRun):
    """Run ``order.generation`` of ``order.replica_id``, as processes of this machine."""

    startup_timeout_seconds: ClassVar[float] = 900.0
    #: How often it is asked whether it serves yet, and how long an answer may take.
    startup_poll_seconds: ClassVar[float] = 2.0
    health_timeout_seconds: ClassVar[float] = 5.0

    def __init__(self, order: "LoadOrder", launch: "WorkerLaunch", log: RunLog,
                 launcher: WorkerLauncher, client: httpx.AsyncClient) -> None:
        """Launch it. ``client``: what asks after its health.

        Raises:
            PortTaken: its port, or the one it is to publish its KV events on, is in use:
                nothing was started.
        """
        super().__init__(order)
        self.launch = launch
        self._log = log
        self._client = client
        self._port = LoopbackPort(order.port)
        self._refuse_a_taken_port()
        env = {**os.environ, **launch.env, **dict(order.device.env)}
        with log.run(order.device.id) as output:
            self._tree = launcher.start(launch, env=LibraryPath.prepend(env, launch.library_dirs),
                                        log=output)
        self.pid = self._tree.pid

    def _refuse_a_taken_port(self) -> None:
        port, model = self.order.port, self.order.model
        if not self._port.is_free():
            raise PortTaken(f"port {port} is in use (a leftover worker?); "
                            f"nothing was started for {model!r}")
        events = self.launch.kv_events.port if self.launch.kv_events is not None else None
        if events and not LoopbackPort(events).is_free():
            raise PortTaken(f"port {events} (its KV events) is in use; nothing was started "
                            f"for {model!r}")

    # --- its start -------------------------------------------------------------------------------
    async def spawned(self) -> None:
        """It is launched when it is made."""

    async def ready(self) -> None:
        """Once its health answers.

        Raises:
            InsufficientMemory: it died of a GPU out of memory (its warm-up included).
            ReplicaStartFailed: it exited, was stopped, or did not serve within
                :attr:`startup_timeout_seconds`.
        """
        model = self.order.model
        url = f"http://127.0.0.1:{self.order.port}{self.launch.health_path}"
        deadline = time.monotonic() + self.startup_timeout_seconds
        while time.monotonic() < deadline:
            serves = False
            with contextlib.suppress(Exception):
                serves = (await self._client.get(url, timeout=self.health_timeout_seconds)
                          ).status_code == 200
            if self.ending:
                raise ReplicaStartFailed(f"{model!r} was stopped while starting")
            code = self.poll()
            if code is not None:
                raise self._why_it_exited(code)
            if serves:
                return
            await asyncio.sleep(self.startup_poll_seconds)
        raise ReplicaStartFailed(f"{model!r} did not become ready within "
                                 f"{self.startup_timeout_seconds:.0f}s")

    def _why_it_exited(self, code: int) -> Exception:
        """As its log says it."""
        model = self.order.model
        failure = self._log.failure()
        said = failure.summary()
        if failure.out_of_device_memory:
            return InsufficientMemory(f"{model!r} ran out of GPU memory while starting on "
                                      f"{self.order.device.id}: {said}; see logs/{model}.log")
        return ReplicaStartFailed(f"{model!r} exited with code {code} during startup"
                                  f"{f': {said}' if said else ''}; see logs/{model}.log")

    # --- its process tree ------------------------------------------------------------------------
    def poll(self) -> Optional[int]:
        return self._tree.poll()

    def terminate(self) -> None:
        self._tree.terminate()

    def kill(self) -> None:
        self._tree.kill()

    async def exited(self, within: float) -> bool:
        return await self._tree.exited(within)

    async def gone(self, within: float) -> bool:
        """Its processes, and its hold on its port."""
        gone = await self._tree.gone(within)
        await self._port.released(within=1.0)
        return gone


class ProcessHost:
    """Where runs start on this machine (a ``ReplicaHost``)."""

    def __init__(self, logs_dir: Path, launcher: Optional[WorkerLauncher] = None) -> None:
        self._logs_dir = logs_dir
        self._launcher = launcher or LocalProcessLauncher()
        #: Asks every run's engine after its health: made for the first, then kept.
        self._client: Optional[httpx.AsyncClient] = None

    def start(self, order: "LoadOrder", launch: "WorkerLaunch") -> EngineProcess:
        """Launch ``order``'s run.

        Raises:
            PortTaken: nothing was started.
        """
        if self._client is None:
            self._client = httpx.AsyncClient()
        return EngineProcess(order, launch, RunLog(self._logs_dir, order.model), self._launcher,
                             self._client)
