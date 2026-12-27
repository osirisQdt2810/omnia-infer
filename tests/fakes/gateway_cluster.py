"""``FakeGatewayCluster``: a multi-process gateway in a test (0.18). The supervisor runs in the
test's own loop, over a scratch home (a ``Container``, as ``serve`` builds it, its pools seeded by
the test), driven by ``MultiProcessGateway``'s own server and hooks; the gateway workers are real
``omnia-infer gateway`` processes (or whatever ``OMNIA_INFER_GATEWAY_COMMAND`` names) accepting on
a real shared socket. Nothing waits on time: it is ready once every worker says ``Ready``.

``ClusterEngine`` is a replica's engine in the same loop (no model): it counts what it holds at
once (in all, and per ``user``, the tenant's marker the tests put in each body), keeps the order
requests reached it in, and can hold each one until the test lets it go (``step``).
``seed_pool`` registers a pool of such replicas on the supervisor; ``key_locally`` (0.19) makes
its replicas stream KV events (as their index sees it) and its prompts keyed by the routing
process's own tokenizer.

Holds: ``ClusterEngine``, ``FakeGatewayCluster``, ``seed_pool``, ``key_locally``.
"""

from __future__ import annotations

import asyncio
import contextlib
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import httpx

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.server.bootstrap.commands.node.fake_engine import FakeEngineServer
from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.bootstrap.gateway.handoff import SharedListener
from omnia_infer.server.bootstrap.gateway.multi.supervisor import MultiProcessGateway


class ClusterEngine(FakeEngineServer):
    """A fake engine that counts and can hold what reaches it."""

    def __init__(self, *, stepped: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        #: With ``stepped``, each chat waits here until the test releases it.
        self.step = asyncio.Semaphore(0) if stepped else None
        self.peak = 0
        self.held_by: dict[str, int] = {}
        self.peak_by: dict[str, int] = {}
        #: Each chat's ``user``, in the order it reached the engine.
        self.arrived: list[str] = []
        self.served = 0
        #: ``/tokenize`` calls it was asked (0.19: only the routing process's shadow checks).
        self.tokenize_calls = 0

    async def _answer(self, writer, method: str, path: str, body: bytes) -> None:
        if path == "/tokenize":
            self.tokenize_calls += 1
        await super()._answer(writer, method, path, body)

    async def _chat(self, writer: asyncio.StreamWriter, request: dict) -> None:
        user = str(request.get("user", ""))
        self.arrived.append(user)
        self.held_by[user] = self.held_by.get(user, 0) + 1
        self.peak_by[user] = max(self.peak_by.get(user, 0), self.held_by[user])
        self.peak = max(self.peak, self.running + 1)
        try:
            if self.step is not None:
                self.running += 1
                try:
                    await self.step.acquire()
                finally:
                    self.running -= 1
            await super()._chat(writer, request)
            self.served += 1
        finally:
            self.held_by[user] -= 1


class _Run:
    """A replica's run that ends only when stopped: its engine is served in this loop."""

    pid = 0

    def __init__(self) -> None:
        self.code: Optional[int] = None

    def poll(self) -> Optional[int]:
        return self.code

    def terminate(self) -> None:
        self.code = 0

    kill = terminate

    async def exited(self, within: float) -> bool:
        return True

    async def gone(self, within: float) -> bool:
        return True


async def seed_pool(container: Container, model: str, engines: list[ClusterEngine], *,
                    sequence_limit: int = 2, depth: int = 4,
                    routing: Optional[RoutingSettings] = None) -> Any:
    """Serve ``engines`` and register a pool of one replica each for ``model`` (CPU mode), its
    rooms of ``depth`` places, fair under tenancy; a request naming ``model`` resolves to it."""
    from omnia_infer.inference.serving.replicas.pool import WorkerPool

    logs = Path(tempfile.mkdtemp(prefix="cluster-"))
    pool = WorkerPool(model, 0, logs, launch_factory=lambda port, device, offload: None,
                      max_concurrency=sequence_limit, max_replicas=len(engines),
                      routing=routing if routing is not None else (
                          RoutingSettings() if len(engines) > 1 else None),
                      fair_queues=container.tenancy)
    for engine in engines:
        started = asyncio.Event()
        engine.task = asyncio.ensure_future(engine.serve(started))
        await started.wait()
        worker, queue = pool._new_replica()
        worker.port, worker._group = engine.port, _Run()
        queue.depth = depth
    ref = ModelRef(model, Mode.CPU)
    container.model_manager.register(ref, "text", pool, "cpu", "fake")
    resolve = container.installed_models.resolve
    container.installed_models.resolve = (
        lambda kind, model_id, mode=None: ref if model_id == model
        else resolve(kind, model_id, mode))
    return pool


def key_locally(pool: Any, files: Any, lanes: Any, block_tokens: int = 16) -> None:
    """``pool``'s replicas stream KV events at ``block_tokens`` (their runs live in its index;
    the engines' caches publish nothing, so the index learns by speculation) and its prompts
    are keyed by ``lanes`` with ``files`` (D31); the engines' ``/tokenize`` is the fallback."""
    from omnia_infer.core.process.loopback_port import LoopbackPort
    from omnia_infer.inference.engines.kv.source import EngineKvEvents
    from omnia_infer.inference.engines.launch import WorkerLaunch
    from omnia_infer.inference.serving.prompts import EngineTokenizer, PromptKeyer

    pool.prompts = PromptKeyer(pool.model_id, files, lanes, EngineTokenizer())
    for worker in pool.workers:  # where an in-process relay listens: nothing publishes there
        worker.launch_spec = WorkerLaunch(("fake",), kv_events=EngineKvEvents(
            f"tcp://127.0.0.1:{LoopbackPort.any_free()}", "vllm", "", "/tokenize"))
        pool.chooser.memory.kv.reset(f"{worker.replica_id}/{worker.generation}", block_tokens)


class FakeGatewayCluster:
    """A supervisor here and ``workers`` gateway processes; :attr:`url` is the public socket."""

    #: How long the workers may take to be ready (a slow runner starts Python slowly).
    ready_seconds = 120.0
    #: How long stopping may take before it fails (a drain that never ends).
    stop_seconds = 90.0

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
            try:  # bounded: a hang fails here, naming who did not exit, not the whole run
                await asyncio.wait_for(server.shutdown(sockets=self._sockets),
                                       self.stop_seconds)
            except asyncio.TimeoutError:
                left = [m.spec.worker_id for m in self.fleet._members if m.tree is not None]
                self.fleet.kill()
                raise AssertionError(f"the supervisor did not stop within "
                                     f"{self.stop_seconds:.0f}s; workers left: {left}") from None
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
        deadline = time.monotonic() + timeout
        while not done():
            assert time.monotonic() < deadline, "timed out waiting"
            await asyncio.sleep(0.02)
