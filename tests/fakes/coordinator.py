"""``FakeCoordinator``: the coordinator's control side in a test's own loop: an ``AgentDirectory``
with a short lease, its ``AgentControl`` and the ``AgentApp`` on a quiet uvicorn on loopback,
for real agent processes to dial."""

from __future__ import annotations

import asyncio
import contextlib

import uvicorn

from omnia_infer.coordinator.agents import AgentDirectory
from omnia_infer.coordinator.agents.listener.app import AgentApp
from omnia_infer.coordinator.agents.listener.control import AgentControl, RunSecret
from tests.helpers import free_port, until


class QuietServer(uvicorn.Server):
    """uvicorn without its own signal handling: the test process keeps its signals."""

    def install_signal_handlers(self) -> None:
        pass

    @contextlib.contextmanager
    def capture_signals(self):
        yield


class FakeCoordinator:
    def __init__(self, *, lease: float = 1.0, heartbeat: float = 0.2, poll: float = 0.5,
                 secret: str = "the-test-run-secret", app_wrapper=None) -> None:
        self.directory = AgentDirectory(lease_seconds=lease, heartbeat_seconds=heartbeat,
                                        poll_seconds=poll)
        self.secret = secret
        self.control = AgentControl(self.directory, RunSecret(secret))
        self.port = free_port()
        self._app = AgentApp(self.control).build()
        if app_wrapper is not None:
            self._app = app_wrapper(self._app)
        self._server = None
        self._task = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def start(self) -> None:
        self._server = QuietServer(uvicorn.Config(self._app, host="127.0.0.1", port=self.port,
                                                  log_level="warning", lifespan="off",
                                                  timeout_graceful_shutdown=1))
        self._task = asyncio.ensure_future(self._server.serve())
        await until(lambda: self._server.started or self._task.done())
        self.directory.start()

    async def stop_listening(self) -> None:
        """The coordinator is gone: nothing answers on its port any more."""
        if self._server is not None:
            self._server.should_exit = True
            await self._task
            self._server = None

    async def stop(self) -> None:
        await self.stop_listening()
        await self.directory.stop()
