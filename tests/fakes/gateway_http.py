"""``HttpVectors``: the gateway worker's HTTP transcript vectors (1.1, D44), recorded through the
Python worker and replayed against any worker, so what a client sees is pinned whatever
implementation answers: each request's status, the headers that matter (``Content-Type``,
``Retry-After``, ``X-Request-Id``, ``WWW-Authenticate``) and its body.

A vector file (``contracts/conformance/gateway/v1/http/<session>.jsonl``) opens with the session's
setup: the home's ``config.toml``, the pools (each model's kind and how its replica answers: a
reply, ``queue_full``, ``model_not_ready``) and the tokens by name. Every next line is one
request (method, path, the token by name, extra headers, a JSON or text body, and whether it
rides the session's one kept connection) and what it is answered; ``"compare": "code"`` pins
only an error body's code (FastAPI words a refused body by its own version). A request that
names no ``X-Request-Id`` is answered a generated one (``<generated>``: 32 hexadecimal digits);
the version is ``<version>`` wherever it shows, and where a refused body's message names the
file of its route (FastAPI's words), the file and line are ``<source>``.

The supervisor and the replicas' fake engines run in the test's loop (``FakeGatewayCluster``);
the workers are real processes, the Python worker's or whatever ``OMNIA_INFER_GATEWAY_COMMAND``
names. ``SCRIPT`` is the sessions' requests, as ``scripts/contracts/record_gateway_http.py``
records them.

Holds: ``EchoEngine``, ``HttpSession``, ``HttpVectors``, ``SCRIPT``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import tempfile
from pathlib import Path
from typing import Any

import httpx

import omnia_infer
from omnia_infer.client.schemas.values import Mode, ModelRef
from tests.fakes.gateway_cluster import FakeGatewayCluster
from tests.fakes.identity import GatedEngine, _Running

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "gateway" / "v1" / \
    "http"
#: The answer headers a vector pins (lowercased); absent from an answer is pinned as null.
PINNED_HEADERS = ("content-type", "retry-after", "x-request-id", "www-authenticate")
GENERATED = "<generated>"
_GENERATED_ID = re.compile(r"[0-9a-f]{32}")
#: Where FastAPI says a refused body's route is defined: a path on the recording machine.
_SOURCE = re.compile(r'File \\"[^"\\]*\\", line \d+, in ')
#: A multipart transcription request's body.
_FORM = ("--b0\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nstt-model\r\n"
         "--b0\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
         "Content-Type: audio/wav\r\n\r\nRIFF0000WAVE\r\n--b0--\r\n")


class EchoEngine(GatedEngine):
    """A fake engine that also answers ``/v1/completions`` and ``/v1/audio/transcriptions``."""

    async def _answer(self, writer: asyncio.StreamWriter, method: str, path: str,
                      body: bytes) -> None:
        if method == "POST" and path == "/v1/completions":
            await self._send(writer, 200, {"id": "cmpl-fake", "object": "text_completion",
                                           "model": self.model,
                                           "choices": [{"index": 0, "text": "tok0 ",
                                                        "finish_reason": "length"}]})
            return
        if method == "POST" and path == "/v1/audio/transcriptions":
            await self._send(writer, 200, f"{len(body)} bytes heard".encode(),
                             "text/plain")
            return
        await super()._answer(writer, method, path, body)


class HttpSession:
    """One vector file's setup on a cluster's container: its pools and its tokens."""

    def __init__(self, cluster: FakeGatewayCluster, setup: dict) -> None:
        self.cluster = cluster
        self.setup = setup
        self.tokens: dict[str, str] = {}
        self._engines: list[EchoEngine] = []
        self._serving: list[asyncio.Task] = []
        self._pools: list[Any] = []

    async def seed(self) -> None:
        container = self.cluster.container
        for token in self.setup["tokens"]:
            self.tokens[token["name"]] = container.tokens.issue(
                token["name"], scopes=tuple(token.get("scopes", ())),
                tenant=token.get("tenant", ""))
        logs = Path(tempfile.mkdtemp(prefix="http-vectors-"))
        seeded = {}
        for pool in self.setup["pools"]:
            ref = ModelRef(pool["model"], Mode.CPU)
            await self._pool(pool, ref, logs)
            seeded[pool["model"]] = ref
        resolve = container.installed_models.resolve
        container.installed_models.resolve = (
            lambda kind, model_id, mode=None: seeded.get(model_id) or resolve(kind, model_id,
                                                                              mode))

    async def _pool(self, pool: dict, ref: ModelRef, logs: Path) -> None:
        from omnia_infer.inference.serving.replicas.pool import WorkerPool

        container = self.cluster.container
        built = WorkerPool(ref.id, 0, logs, launch_factory=lambda port, device, offload: None,
                           max_concurrency=1, fair_queues=container.tenancy)
        worker, queue = built._new_replica()
        if pool["answers"] == "model_not_ready":
            worker._start = asyncio.get_running_loop().create_future()
        else:
            engine = EchoEngine(model=ref.id, port=0)
            started = asyncio.Event()
            self._serving.append(asyncio.ensure_future(engine.serve(started)))
            await started.wait()
            self._engines.append(engine)
            worker.port, worker._group = engine.port, _Running()
            if pool["answers"] == "queue_full":
                queue.depth = 0
        container.model_manager.register(ref, pool.get("kind", "text"), built, "cpu", "fake")
        if pool["answers"] == "model_not_ready":
            built.load_wait_seconds = 0.2  # (registering sets the home's own)
        self._pools.append(built)

    async def close(self) -> None:
        for task in self._serving:
            task.cancel()
        await asyncio.gather(*self._serving, return_exceptions=True)
        for pool in self._pools:
            for worker in pool.workers:
                if worker._start is not None and not worker._start.done():
                    worker._start.cancel()

    def request(self, step: dict) -> httpx.Request:
        """``step`` as the request it sends (its token by name; "wrong" is a wrong one)."""
        headers = dict(step.get("headers", {}))
        token = step.get("token")
        if token:
            headers["Authorization"] = "Bearer " + self.tokens.get(token, "omnia-wrong-token")
        if "body" in step:
            content = json.dumps(step["body"]).encode()
            headers.setdefault("Content-Type", "application/json")
        elif "body_text" in step:
            content = step["body_text"].encode()
        elif "body_base64" in step:
            content = base64.b64decode(step["body_base64"])
        else:
            content = None
        return httpx.Request(step["method"], self.cluster.url + step["path"], headers=headers,
                             content=content)

    @staticmethod
    def answer(step: dict, response: httpx.Response) -> dict:
        """What a vector pins of ``response``."""
        headers = {name: response.headers.get(name) for name in PINNED_HEADERS}
        sent = {k.lower(): v for k, v in step.get("headers", {}).items()}
        rid = headers["x-request-id"]
        if "x-request-id" not in sent and rid is not None and _GENERATED_ID.fullmatch(rid):
            headers["x-request-id"] = GENERATED
        body = response.text.replace(omnia_infer.__version__, "<version>")
        return {"status": response.status_code, "headers": headers,
                "body": _SOURCE.sub('File \\"<source>\\", line <n>, in ', body)}


class HttpVectors:
    """Runs a vector file's requests through a cluster and collects the answers."""

    @staticmethod
    def read(path: Path) -> tuple[dict, list[dict]]:
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        return lines[0], lines[1:]

    @staticmethod
    async def run(root: Path, setup: dict, steps: list[dict]) -> list[dict]:
        """Each step's answer, in order."""
        cluster = FakeGatewayCluster(root, workers=2, config=setup.get("config", ""))
        session = HttpSession(cluster, setup)
        await session.seed()
        answers = []
        try:
            async with cluster:
                async with httpx.AsyncClient(timeout=60.0) as kept:
                    for step in steps:
                        request = session.request(step)
                        if step.get("connection") == "kept":
                            response = await kept.send(request)
                        else:
                            async with httpx.AsyncClient(timeout=60.0) as own:
                                response = await own.send(request)
                        answers.append(session.answer(step, response))
        finally:
            await session.close()
        return answers

    @staticmethod
    async def families(root: Path, setup: dict, steps: list[dict]) -> list[Any]:
        """Each worker's metrics families once ``steps`` are answered and counted (pulled from
        the workers as a scrape pulls them)."""
        cluster = FakeGatewayCluster(root, workers=2, config=setup.get("config", ""))
        session = HttpSession(cluster, setup)
        await session.seed()
        try:
            async with cluster:
                for step in steps:
                    async with httpx.AsyncClient(timeout=60.0) as own:
                        await own.send(session.request(step))
                last, settled = None, 0
                while settled < 5:  # until the workers' counts stop moving
                    families = await cluster.channel.families()
                    counted = sum(sample.value for family in families
                                  for f in family.families if f.name == "omnia_infer_requests_total"
                                  for sample in f.samples)
                    settled = settled + 1 if counted == last else 0
                    last = counted
                    await asyncio.sleep(0.05)
                return families
        finally:
            await session.close()

    @staticmethod
    def write(path: Path, setup: dict, steps: list[dict], answers: list[dict]) -> None:
        lines = [json.dumps(setup)]  # in the script's order: a body is sent as written
        lines += [json.dumps({**step, "expect": answer})
                  for step, answer in zip(steps, answers, strict=True)]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _chat(name: str, model: str = "chat-model", **extra: Any) -> dict:
    body = {"model": model, "max_tokens": 2,
            "messages": [{"role": "user", "content": f"hello from {name}"}]}
    if extra.pop("stream", False):
        body["stream"] = True
    step = {"name": name, "method": "POST", "path": "/v1/chat/completions", "token": "user",
            "headers": {"X-Request-Id": f"http-{name.replace(' ', '-')}"}, "body": body}
    step.update(extra)
    return step


_PLAIN_POOLS = [{"model": "chat-model", "answers": "reply"},
                {"model": "embed-model", "kind": "embeddings", "answers": "reply"},
                {"model": "full-model", "answers": "queue_full"},
                {"model": "cold-model", "answers": "model_not_ready"},
                {"model": "stt-model", "kind": "stt", "answers": "reply"}]
_LOCKED_CLIENT = {"X-Forwarded-For": "203.0.113.7"}

#: Each session's setup and requests.
SCRIPT: dict[str, tuple[dict, list[dict]]] = {
    "plain": ({"comment": "The public surface a worker serves itself, and what it relays: "
                          "replies, streams, refusals, the access guard and the lockout.",
               "config": "", "pools": _PLAIN_POOLS,
               "tokens": [{"name": "user"}, {"name": "reader", "scopes": ["models.read"]}]}, [
        {"name": "health", "method": "GET", "path": "/health"},
        _chat("chat"),
        _chat("chat stream", stream=True),
        {"name": "completion", "method": "POST", "path": "/v1/completions", "token": "user",
         "headers": {"X-Request-Id": "http-completion"},
         "body": {"model": "chat-model", "prompt": "hi", "max_tokens": 1}},
        {"name": "embeddings", "method": "POST", "path": "/v1/embeddings", "token": "user",
         "headers": {"X-Request-Id": "http-embeddings"},
         "body": {"model": "embed-model", "input": "hello"}},
        {**_chat("generated id"), "headers": {}},
        _chat("no token", token=None),
        _chat("wrong token", token="wrong"),
        _chat("scope", token="reader"),
        _chat("bad mode", headers={"X-Request-Id": "http-bad-mode", "X-Omnia-Mode": "tpu"}),
        _chat("unknown model", model="no-such-model"),
        _chat("queue full", model="full-model"),
        _chat("model not ready", model="cold-model"),
        {**_chat("no model"), "body": {"messages": [{"role": "user", "content": "hi"}]},
         "compare": "code"},
        {"name": "not json", "method": "POST", "path": "/v1/chat/completions", "token": "user",
         "headers": {"X-Request-Id": "http-not-json", "Content-Type": "application/json"},
         "body_text": "{not json", "compare": "code"},
        {**_chat("stream not a bool"),
         "body": {"model": "chat-model", "stream": "yes", "messages": []}},
        {"name": "transcription", "method": "POST", "path": "/v1/audio/transcriptions",
         "token": "user", "headers": {"X-Request-Id": "http-transcription",
                                      "Content-Type": "multipart/form-data; boundary=b0"},
         "body_text": _FORM},
        {"name": "models", "method": "GET", "path": "/v1/models", "token": "user",
         "headers": {"X-Request-Id": "http-models"}},
        *[_chat(f"wrong token kept {n}", token="wrong", connection="kept",
                headers={"X-Request-Id": f"http-lockout-{n}", **_LOCKED_CLIENT})
          for n in range(1, 11)],
        _chat("locked out", connection="kept",
              headers={"X-Request-Id": "http-locked", **_LOCKED_CLIENT}),
    ]),
    "tenancy": ({"comment": "Under tenancy: a tenant over its rate, and one whose terms do "
                            "not list the model.",
                 "config": '[tenants]\n\n[tenants."limited"]\nrequests_per_minute = 1\n\n'
                           '[tenants."boxed"]\nmodels = ["other-*"]\n',
                 "pools": [{"model": "chat-model", "answers": "reply"}],
                 "tokens": [{"name": "limited"}, {"name": "boxed"}]}, [
        _chat("rate first", token="limited"),
        _chat("rate limited", token="limited"),
        _chat("model not allowed", token="boxed"),
    ]),
}


async def record(root: Path) -> list[Path]:
    """Every session of :data:`SCRIPT` through the workers, written as its vector file."""
    written = []
    for name, (setup, steps) in SCRIPT.items():
        answers = await HttpVectors.run(root / name, setup, steps)
        path = VECTORS / f"{name}.jsonl"
        HttpVectors.write(path, setup, steps, answers)
        written.append(path)
    return written
