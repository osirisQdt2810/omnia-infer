"""``IdentitySession``: one scripted session through a gateway, recorded as a transcript (0.18's
byte-identity check for ``[gateway] workers = 1``).

It seeds a :class:`~omnia_infer.server.bootstrap.container.Container` with pools whose replicas
are :class:`GatedEngine` servers in this process (no model, deterministic replies), each set up
to answer one way: a reply, a stream, ``queue_full``, a saturated ``429``, ``model_not_ready``,
``unknown_model``, and under tenancy ``rate_limited`` and a displacement. The script then runs
through any ``httpx.AsyncClient``: the in-process app, or the real sockets of a multi-process
gateway whose supervisor is this container. Waits are on state (a held request, a waiting room's
count), never on time, so the transcript is the same on a slow runner.

Every request carries a fixed ``X-Request-Id``. The transcript keeps each answer's status, its
headers (``date`` and ``server`` aside: the socket's server adds them) and its body. What changes
from run to run in ``/admin/routes`` (the epoch, ports, replica keys) and in ``/metrics`` (every
timing: a histogram's buckets and sum) is masked, with those answers' lengths; so is the
version, wherever it shows, and which KV implementation runs (1.1, D43: native where its wheel
imports).
"""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import httpx

import omnia_infer
from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.server.bootstrap.commands.node.fake_engine import FakeEngineServer

#: The tenancy session's table: one tenant held to a request a minute.
TENANTS_TOML = '[tenants]\n\n[tenants."limited"]\nrequests_per_minute = 1\n'
#: Answer headers a socket's server adds on its own: never part of the transcript.
_SERVER_HEADERS = frozenset({"date", "server"})
#: The answers whose bodies are masked in part: their length is too.
_MASKED = frozenset({"metrics", "routes"})
_SAMPLE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?P<labels>\{.*\})? (?P<value>\S+)$")


class GatedEngine(FakeEngineServer):
    """A fake engine whose chat requests asking ``"hold": true`` wait for :attr:`gate`; it also
    answers ``/v1/embeddings`` with a fixed vector."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.gate = asyncio.Event()
        #: Chat requests waiting at the gate now.
        self.held = 0

    async def _chat(self, writer: asyncio.StreamWriter, request: dict) -> None:
        if request.get("hold"):
            self.held += 1
            try:
                await self.gate.wait()
            finally:
                self.held -= 1
        await super()._chat(writer, request)

    async def _answer(self, writer: asyncio.StreamWriter, method: str, path: str,
                      body: bytes) -> None:
        if method == "POST" and path == "/v1/embeddings":
            await self._send(writer, 200, {
                "object": "list", "model": self.model,
                "data": [{"object": "embedding", "index": 0, "embedding": [0.0, 0.5]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1}})
            return
        await super()._answer(writer, method, path, body)


class _Running:
    """A replica's run that ends only when it is stopped: the engine is served in this
    process."""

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


class IdentitySession:
    """The pools a session's script needs, on one container, and the script itself."""

    #: How long a wait on state may take before the script gives up (a hung gateway).
    wait_seconds = 30.0

    def __init__(self, container: Any, *, tenancy: bool = False) -> None:
        self.container = container
        self.tenancy = tenancy
        self.engines: dict[str, GatedEngine] = {}
        self.pools: dict[str, Any] = {}
        self._serving: list[asyncio.Task] = []
        self._requests = 0
        self.user = container.tokens.issue("user")
        self.admin = container.tokens.issue("operator", admin=True)
        self.limited = container.tokens.issue("limited")
        self.noisy = container.tokens.issue("noisy")
        self.quiet = container.tokens.issue("quiet")

    # --- the pools ---------------------------------------------------------------------------
    async def seed(self) -> None:
        """Serve the engines and register a pool per model, each answering one way."""
        logs = Path(tempfile.mkdtemp(prefix="identity-"))
        await self._pool("chat-model", logs)
        await self._pool("embed-model", logs, kind="embeddings")
        full = await self._pool("full-model", logs, concurrency=1)
        full._queues[0].depth = 0
        if self.tenancy:
            fair = await self._pool("fair-model", logs, concurrency=1)
            fair._queues[0].depth = 2
        else:
            await self._pool("busy-model", logs, concurrency=1, routing=RoutingSettings(
                saturation="enforce", saturation_waiting=1))
            await self._cold("cold-model", logs)
        resolve = self.container.installed_models.resolve
        seeded = {model: ModelRef(model, Mode.CPU) for model in self.pools}

        def resolved(kind: str, model_id: str, mode: Optional[Mode] = None) -> ModelRef:
            ref = seeded.get(model_id)
            return ref if ref is not None else resolve(kind, model_id, mode)

        self.container.installed_models.resolve = resolved

    async def _pool(self, model: str, logs: Path, *, kind: str = "text", concurrency: int = 4,
                    routing: Optional[RoutingSettings] = None) -> Any:
        from omnia_infer.inference.serving.replicas.pool import WorkerPool

        engine = GatedEngine(model=model, port=0)
        started = asyncio.Event()
        self._serving.append(asyncio.ensure_future(engine.serve(started)))
        await started.wait()
        pool = WorkerPool(model, 0, logs, launch_factory=lambda port, device, offload: None,
                          max_concurrency=concurrency, routing=routing,
                          fair_queues=self.tenancy)
        worker, _queue = pool._new_replica()
        worker.port = engine.port
        worker._group = _Running()
        self.container.model_manager.register(ModelRef(model, Mode.CPU), kind, pool, "cpu",
                                              "fake")
        self.engines[model] = engine
        self.pools[model] = pool
        return pool

    async def _cold(self, model: str, logs: Path) -> None:
        """A pool whose one replica is starting and never ready: a request waits for its
        start for a fifth of a second, then is answered ``model_not_ready``."""
        from omnia_infer.inference.serving.replicas.pool import WorkerPool

        pool = WorkerPool(model, 0, logs, launch_factory=lambda port, device, offload: None)
        worker, _queue = pool._new_replica()
        worker._start = asyncio.get_running_loop().create_future()
        self.container.model_manager.register(ModelRef(model, Mode.CPU), "text", pool, "cpu",
                                              "fake")
        pool.load_wait_seconds = 0.2
        self.pools[model] = pool

    async def close(self) -> None:
        for engine in self.engines.values():
            engine.gate.set()
        for task in self._serving:
            task.cancel()
        await asyncio.gather(*self._serving, return_exceptions=True)
        for pool in self.pools.values():
            for worker in pool.workers:
                if worker._start is not None and not worker._start.done():
                    worker._start.cancel()

    # --- the script --------------------------------------------------------------------------
    async def run(self, client: httpx.AsyncClient) -> list[dict]:
        """The session's transcript: one entry per answer, in the script's order."""
        script = self._tenancy_script if self.tenancy else self._plain_script
        return await script(client)

    async def _plain_script(self, client: httpx.AsyncClient) -> list[dict]:
        out = [await self._chat(client, "chat non-stream", "chat-model"),
               await self._chat(client, "chat stream", "chat-model", stream=True),
               await self._post(client, "embeddings", "/v1/embeddings",
                                {"model": "embed-model", "input": "hello"}),
               await self._chat(client, "queue_full", "full-model")]
        out += await self._saturated(client)
        out += [await self._chat(client, "model_not_ready", "cold-model"),
                await self._chat(client, "unknown_model", "no-such-model")]
        return out + await self._views(client)

    async def _tenancy_script(self, client: httpx.AsyncClient) -> list[dict]:
        out = [await self._chat(client, "rate_limited first", "chat-model", token=self.limited),
               await self._chat(client, "rate_limited", "chat-model", token=self.limited)]
        out += await self._displaced(client)
        return out + [await self._get(client, "metrics", "/metrics")]

    async def _saturated(self, client: httpx.AsyncClient) -> list[dict]:
        """One request held on the one slot, one waiting for it, and a third finds every replica
        saturated (``saturation_waiting = 1``, enforced): 429."""
        engine, room = self.engines["busy-model"], self.pools["busy-model"]._queues[0]
        held = self._later(self._chat(client, "saturated held", "busy-model", hold=True))
        await self._until(lambda: engine.held == 1)
        waiting = self._later(self._chat(client, "saturated waiting", "busy-model"))
        await self._until(lambda: room.waiting == 1)
        refused = await self._chat(client, "saturated", "busy-model")
        engine.gate.set()
        return [refused, await held, await waiting]

    async def _displaced(self, client: httpx.AsyncClient) -> list[dict]:
        """A fair room of one slot and two places: a noisy tenant's request runs, two more of
        its wait, and a quiet tenant's takes the younger one's place (answered 429
        ``fair_share``)."""
        engine, room = self.engines["fair-model"], self.pools["fair-model"]._queues[0]
        held = self._later(self._chat(client, "fair held", "fair-model", hold=True,
                                      token=self.noisy))
        await self._until(lambda: engine.held == 1)
        older = self._later(self._chat(client, "fair older", "fair-model", token=self.noisy))
        await self._until(lambda: room.waiting == 1)
        displaced = self._later(self._chat(client, "displaced", "fair-model", token=self.noisy))
        await self._until(lambda: room.waiting == 2)
        quiet = self._later(self._chat(client, "fair quiet", "fair-model", token=self.quiet))
        answered = await displaced
        engine.gate.set()
        return [answered, await older, await quiet, await held]

    async def _views(self, client: httpx.AsyncClient) -> list[dict]:
        return [await self._get(client, "metrics", "/metrics"),
                await self._get(client, "routes", "/admin/routes", token=self.admin),
                await self._get(client, "openapi", "/openapi.json", token="")]

    # --- requests ----------------------------------------------------------------------------
    async def _chat(self, client: httpx.AsyncClient, name: str, model: str, *,
                    stream: bool = False, hold: bool = False,
                    token: Optional[str] = None) -> dict:
        body: dict[str, Any] = {"model": model, "max_tokens": 4,
                                "messages": [{"role": "user", "content": f"hello from {name}"}]}
        if stream:
            body["stream"] = True
        if hold:
            body["hold"] = True
        return await self._post(client, name, "/v1/chat/completions", body, token=token)

    async def _post(self, client: httpx.AsyncClient, name: str, path: str, body: dict, *,
                    token: Optional[str] = None) -> dict:
        response = await client.post(path, json=body, headers=self._headers(token))
        return self._entry(name, response)

    async def _get(self, client: httpx.AsyncClient, name: str, path: str, *,
                   token: Optional[str] = None) -> dict:
        if name == "metrics":
            await self._counted()
        response = await client.get(path, headers=self._headers(token))
        return self._entry(name, response)

    async def _counted(self) -> None:
        """Until every answer so far is counted: a gateway worker counts its own once its
        answer is out, a moment after the client has it (one process: at once)."""
        sent = self._requests

        async def counted() -> float:
            samples = Transcript.samples(Transcript.metrics(
                await self.container.render_metrics()))
            return sum(v for k, v in samples.items() if k.startswith("omnia_infer_requests_total"))

        deadline = time.monotonic() + self.wait_seconds
        while await counted() < sent:
            assert time.monotonic() < deadline, "timed out waiting for the counts"
            await asyncio.sleep(0.01)

    def _headers(self, token: Optional[str]) -> dict[str, str]:
        self._requests += 1
        headers = {"X-Request-Id": f"identity-{self._requests:02d}"}
        token = self.user if token is None else token
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _entry(self, name: str, response: httpx.Response) -> dict:
        headers = [[k, "<masked>" if k.lower() == "content-length" and name in _MASKED else v]
                   for k, v in response.headers.multi_items()
                   if k.lower() not in _SERVER_HEADERS]
        return {"name": name, "status": response.status_code, "headers": headers,
                "body": Transcript.body(name, response.text.replace(omnia_infer.__version__,
                                                                    "<version>"))}

    @staticmethod
    def _later(step: Awaitable[dict]) -> "asyncio.Future[dict]":
        return asyncio.ensure_future(step)

    async def _until(self, done: Callable[[], bool]) -> None:
        deadline = time.monotonic() + self.wait_seconds
        while not done():
            assert time.monotonic() < deadline, "timed out waiting"
            await asyncio.sleep(0.01)


class Transcript:
    """What of an answer's body a transcript keeps: everything, but what changes run to run."""

    @staticmethod
    def body(name: str, text: str) -> Any:
        if name == "metrics":
            return Transcript.metrics(text)
        if name == "routes":
            return Transcript.routes(json.loads(text))
        return text

    @staticmethod
    def metrics(text: str) -> list[str]:
        """Every line; a histogram's buckets and sum (timings) masked, its count kept, and the
        KV implementation's name."""
        lines = []
        for line in re.sub(r'implementation="(rust|python)"', 'implementation="<kv>"',
                           text).splitlines():
            match = _SAMPLE.match(line)
            if match is not None and match["name"].endswith(("_bucket", "_sum")):
                line = f"{match['name']}{match['labels'] or ''} <timing>"
            lines.append(line)
        return lines

    @staticmethod
    def routes(table: dict) -> dict:
        """``/admin/routes`` with its epoch, versions, ports and replica keys masked."""
        masked = {"epoch", "version", "base_url", "key"}

        def walk(value: Any) -> Any:
            if isinstance(value, dict):
                return {k: (f"<{k}>" if k in masked else walk(v)) for k, v in value.items()}
            if isinstance(value, list):
                return [walk(v) for v in value]
            return value

        return walk(table)

    @staticmethod
    def samples(lines: list[str]) -> dict[str, float]:
        """A transcript's ``/metrics`` lines as ``name{labels} -> value`` (masked ones aside)."""
        out = {}
        for line in lines:
            match = _SAMPLE.match(line)
            if match is not None and match["value"] != "<timing>":
                out[f"{match['name']}{match['labels'] or ''}"] = float(match["value"])
        return out
