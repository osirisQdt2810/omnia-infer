"""``FakeGatewayCluster``: a multi-process gateway in a test (0.18). The supervisor runs in the
test's own loop, over a scratch home (a ``Container``, as ``serve`` builds it, its pools seeded by
the test), driven by ``MultiProcessGateway``'s own server and hooks; the gateway workers are real
``omnia-infer gateway`` processes (or whatever ``OMNIA_INFER_GATEWAY_COMMAND`` names) accepting on
a real shared socket. Nothing waits on time: it is ready once every worker says ``Ready``.
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Optional

import httpx

from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.bootstrap.gateway import MultiProcessGateway, SharedListener


class FakeGatewayCluster:
    """A supervisor here and ``workers`` gateway processes; :attr:`url` is the public socket."""

    #: How long the workers may take to be ready (a slow runner starts Python slowly).
    ready_seconds = 120.0

    def __init__(self, root: Path, *, workers: int = 3, config: str = "") -> None:
        """``config``: the scratch home's ``config.toml`` (``[tenants]``, ``[queue]`` ...)."""
        root.mkdir(parents=True, exist_ok=True)
        if config:
            (root / "config.toml").write_text(config, encoding="utf-8")
        self.workers = workers
        self.container = Container(root, workers=workers)
        self.listener = SharedListener.bind("127.0.0.1", 0)
        self.gateway = MultiProcessGateway(self.container, host="127.0.0.1",
                                           port=self.listener.port, workers=workers,
                                           listener=self.listener)
        self.url = f"http://127.0.0.1:{self.listener.port}"
        self._server = None
        self._sockets: list = []

    @property
    def channel(self):
        return self.container.gateway_channel

    @property
    def fleet(self):
        return self.gateway.fleet

    async def start(self) -> None:
        """Serve the supervisor's apps in this loop, start the workers, wait until all are
        ready."""
        self._server, self._sockets = self.gateway.server()
        config = self._server.config
        config.load()
        self._server.lifespan = config.lifespan_class(config)
        await self._server.startup(sockets=self._sockets)
        await self.until(lambda: len(self.channel.ready()) == self.workers, self.ready_seconds)

    async def stop(self) -> None:
        """Drain every worker, then stop the supervisor (its agents and models)."""
        if self._server is not None:
            server, self._server = self._server, None
            await server.shutdown(sockets=self._sockets)
        for sock in self._sockets:
            with contextlib.suppress(Exception):
                sock.close()
        self.listener.close()

    async def __aenter__(self) -> FakeGatewayCluster:
        await self.start()
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.stop()

    def client(self, token: Optional[str] = None, **kwargs) -> httpx.AsyncClient:
        """A client of the public socket (``token`` as its bearer)."""
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return httpx.AsyncClient(base_url=self.url, headers=headers,
                                 timeout=httpx.Timeout(60.0), **kwargs)

    @staticmethod
    async def until(done, timeout: float = 60.0) -> None:
        """Wait for ``done()`` (state, never time), failing after ``timeout`` seconds."""
        async with asyncio.timeout(timeout):
            while not done():
                await asyncio.sleep(0.02)
