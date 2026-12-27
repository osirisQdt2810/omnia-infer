"""``omnia-infer fake-engine``: an engine with no model behind it, for a cluster with no GPU (§5.6)
and for the agent's conformance run (D16): it answers what an engine's replica answers, with
deterministic tokens at a set rate.

Holds: ``FakeEngineServer`` (the engine: one asyncio loop, the stdlib only) and
``FakeEngineCommand``.

It serves ``GET /health`` (503 until ``--load-seconds`` have passed, then 200), ``GET /metrics``
(vLLM's running/waiting/KV gauges, from the requests it holds), ``GET /v1/models``,
``POST /v1/chat/completions`` (``max_tokens`` tokens, or ``--tokens``; streamed as SSE when
asked) and ``POST /tokenize`` (a deterministic fake tokenizer), over HTTP/1.1 with keep-alive.
With ``--kv-blocks`` it keeps a prefix cache (``FakePrefixCache``): each reply's usage says its
cached tokens, ``/metrics`` carries vLLM's prefix-cache counters, a prompt's uncached tokens cost
``--prefill-ms-per-token`` each, and with ``--kv-events`` every change is published as vLLM
publishes it. With ``--tokenizer DIR`` (0.19, the ``[kv]`` extra) its ``/tokenize`` and its prefix
cache read a real tokenizer and chat template from ``DIR``, as vLLM does. It is never in the catalog
and never listed by ``/admin/engines``: an agent runs it only when a launch names it.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import time
import urllib.parse
from typing import Optional

from omnia_infer.inference.engines.kv.zmtp import ZmtpPublisher
from omnia_infer.inference.serving.routing.request import RouteRequest
from omnia_infer.server.bootstrap.commands.node.fake_cache import FakePrefixCache
from omnia_infer.server.bootstrap.commands.subcommand import Command

#: The KV cache one request takes, as a share: the gauge follows the requests held.
_KV_PER_REQUEST = 1 / 16
_REASONS = {200: "OK", 404: "Not Found", 503: "Service Unavailable"}


class FakeEngineServer:
    """One replica's engine, as seen from outside."""

    def __init__(self, *, model: str = "fake", host: str = "127.0.0.1", port: int = 0,
                 load_seconds: float = 0.0, tokens: int = 8, tokens_per_s: float = 0.0,
                 kv_events: str = "", kv_blocks: int = 0, block_tokens: int = 16,
                 prefill_ms_per_token: float = 0.0, tokenizer: str = "") -> None:
        """``kv_events``: the endpoint its prefix cache's KV events are published to ("":
        none); ``kv_blocks``: that cache's size in blocks (0: no prefix cache, nothing
        cached); ``prefill_ms_per_token``: what each uncached prompt token costs before the
        first token."""
        self.model = model
        self.host = host
        self.port = port
        self.load_seconds = load_seconds
        self.tokens = tokens
        #: Tokens a second, per request; 0: as fast as it can.
        self.tokens_per_s = tokens_per_s
        #: Chat requests being answered right now.
        self.running = 0
        self._began = time.monotonic()
        self.prefill_ms_per_token = prefill_ms_per_token
        self.kv_events = kv_events
        self.cache = FakePrefixCache(kv_blocks, block_tokens) if kv_blocks > 0 else None
        #: Prompt tokens asked for, and of those found cached (vLLM's two counters).
        self.queries = self.hits = 0
        #: ``--tokenizer``'s files read (None: the deterministic fake tokenizer).
        self._tokenizer = self._local(tokenizer) if tokenizer else None
        self._memo: dict[str, list[int]] = {}
        #: Its open connections, closed when it stops (a client's keep-alive one among them).
        self._writers: set[asyncio.StreamWriter] = set()

    @property
    def ready(self) -> bool:
        return time.monotonic() - self._began >= self.load_seconds

    async def serve(self, started: Optional[asyncio.Event] = None) -> None:
        """Serve until cancelled; ``started`` is set once it listens (:attr:`port` then holds
        the port it got)."""
        server = await asyncio.start_server(self._connection, self.host, self.port)
        self.port = server.sockets[0].getsockname()[1]
        publisher = None
        if self.cache is not None and self.kv_events:
            parts = urllib.parse.urlsplit(self.kv_events)
            publisher = self.cache.publisher = ZmtpPublisher(parts.hostname or "127.0.0.1",
                                                             parts.port or 0)
            publisher.start()
        if started is not None:
            started.set()
        try:
            # Not serve_forever(): cancelled, it awaits wait_closed itself, which from Python
            # 3.12 waits for every connection, a client's idle keep-alive one too: forever.
            await asyncio.get_running_loop().create_future()  # serving since start_server
        finally:
            # Its connections closed first, so wait_closed ends.
            server.close()
            for writer in list(self._writers):
                writer.close()
            await server.wait_closed()
            if publisher is not None:
                await publisher.aclose()

    async def _connection(self, reader: asyncio.StreamReader,
                          writer: asyncio.StreamWriter) -> None:
        self._writers.add(writer)
        try:
            while True:
                request = await self._request(reader)
                if request is None:
                    break
                await self._answer(writer, *request)
        except (ConnectionError, asyncio.IncompleteReadError, ValueError):
            pass
        finally:
            self._writers.discard(writer)
            writer.close()

    @staticmethod
    async def _request(reader: asyncio.StreamReader) -> Optional[tuple[str, str, bytes]]:
        """The next request on the connection: method, path and body; None at its end."""
        line = await reader.readline()
        if not line.strip():
            return None
        method, path, _version = line.decode("latin-1").split(" ", 2)
        length = 0
        while (header := await reader.readline()) not in (b"\r\n", b"\n", b""):
            name, _, value = header.decode("latin-1").partition(":")
            if name.strip().lower() == "content-length":
                length = int(value.strip())
        return method, path.split("?", 1)[0], await reader.readexactly(length)

    async def _answer(self, writer: asyncio.StreamWriter, method: str, path: str,
                      body: bytes) -> None:
        if method == "GET" and path == "/health":
            await self._send(writer, 200 if self.ready else 503, {"ready": self.ready})
        elif method == "GET" and path == "/metrics":
            await self._send(writer, 200, self.metrics().encode(), "text/plain; version=0.0.4")
        elif method == "GET" and path == "/v1/models":
            await self._send(writer, 200, {"object": "list",
                                           "data": [{"id": self.model, "object": "model"}]})
        elif method == "POST" and path == "/v1/chat/completions":
            await self._chat(writer, json.loads(body or b"{}"))
        elif method == "POST" and path == "/tokenize":
            tokens = self.tokenized(json.loads(body or b"{}"))
            await self._send(writer, 200, {"count": len(tokens), "max_model_len": 1 << 20,
                                           "tokens": tokens})
        else:
            await self._send(writer, 404, {"error": {"message": "not found"}})

    @staticmethod
    def _local(directory: str):
        from pathlib import Path

        from omnia_infer.inference.serving.prompts.files import TokenizerFiles
        from omnia_infer.inference.serving.prompts.local import LocalTokenizer

        files = TokenizerFiles.of(Path(directory))
        if files is None:
            raise SystemExit(f"fake-engine: no tokenizer.json in {directory}")
        return LocalTokenizer(files)

    def tokenized(self, request: dict) -> list[int]:
        """``request``'s tokens: ``--tokenizer``'s, else the fake tokenizer's."""
        if self._tokenizer is None:
            return self.tokens_of(request)
        body = {k: v for k, v in request.items() if k not in ("stream", "max_tokens")}
        if "messages" in body:
            body.setdefault("add_special_tokens", False)
        # A repeated prompt is tokenised once (a rig's engine should cost what a model's does
        # not: nothing the gateway is measured for).
        key = json.dumps(body, sort_keys=True)
        tokens = self._memo.get(key)
        if tokens is None:
            tokens = self._memo[key] = self._tokenizer.ids(body)
            if len(self._memo) > 256:
                self._memo.pop(next(iter(self._memo)))
        return tokens

    @staticmethod
    def tokens_of(request: dict) -> list[int]:
        """A deterministic fake tokenizer: a chat's canonical text (D21's, as the router reads
        it) and, when a generation prompt is added, a marker; or a completion's prompt; one
        token per 4 UTF-8 bytes. A chat request and its ``/tokenize`` body read the same."""
        if isinstance(request.get("messages"), list):
            text = RouteRequest._prompt({"messages": request["messages"],
                                         "tools": request.get("tools")})
            if request.get("add_generation_prompt", True):
                text += "\x1d<assistant>"
        else:
            prompt = request.get("prompt")
            text = prompt if isinstance(prompt, str) else ""
        data = text.encode("utf-8", "surrogatepass")
        return [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)]

    def metrics(self) -> str:
        """vLLM's three load gauges, as its ``/metrics`` names them; with a prefix cache, its
        two prefix-cache counters too."""
        labels = f'{{model_name="{self.model}"}}'
        cache = (f"# TYPE vllm:prefix_cache_queries_total counter\n"
                 f"vllm:prefix_cache_queries_total{labels} {float(self.queries)}\n"
                 f"# TYPE vllm:prefix_cache_hits_total counter\n"
                 f"vllm:prefix_cache_hits_total{labels} {float(self.hits)}\n"
                 if self.cache is not None else "")
        return cache + (f"# TYPE vllm:num_requests_running gauge\n"
                f"vllm:num_requests_running{labels} {float(self.running)}\n"
                f"# TYPE vllm:num_requests_waiting gauge\n"
                f"vllm:num_requests_waiting{labels} 0.0\n"
                f"# TYPE vllm:kv_cache_usage_perc gauge\n"
                f"vllm:kv_cache_usage_perc{labels} {min(1.0, self.running * _KV_PER_REQUEST)}\n")

    async def _prefill(self, request: dict) -> dict:
        """The prompt through the prefix cache, its uncached part's cost waited out; its
        usage's prompt figures."""
        if self.cache is None:  # no prefix cache: no tokenizer either, as before 0.17
            return {"prompt_tokens": 1}
        tokens = self.tokenized(request)
        cached = self.cache.serve(tokens)
        self.queries += len(tokens)
        self.hits += cached
        await self.cache.flush()
        if self.prefill_ms_per_token > 0:
            await asyncio.sleep((len(tokens) - cached) * self.prefill_ms_per_token / 1000)
        return {"prompt_tokens": len(tokens), "prompt_tokens_details": {"cached_tokens": cached}}

    async def _chat(self, writer: asyncio.StreamWriter, request: dict) -> None:
        count = int(request.get("max_tokens") or self.tokens)
        gap = 1.0 / self.tokens_per_s if self.tokens_per_s > 0 else 0.0
        self.running += 1
        try:
            prompt = await self._prefill(request)
            usage = {**prompt, "completion_tokens": count,
                     "total_tokens": prompt["prompt_tokens"] + count}
            if not request.get("stream"):
                await asyncio.sleep(gap * count)
                await self._send(writer, 200, self._completion(count, usage))
                return
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                         b"Transfer-Encoding: chunked\r\n\r\n")
            for index in range(count):
                await asyncio.sleep(gap)
                await self._chunk(writer, self._delta(f"tok{index} "))
            await self._chunk(writer, self._delta(None, finish="length"))
            if (request.get("stream_options") or {}).get("include_usage"):
                await self._chunk(writer, {"id": "chatcmpl-fake", "choices": [],
                                           "usage": usage})
            await self._chunk(writer, "[DONE]")
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        finally:
            self.running -= 1

    @staticmethod
    async def _chunk(writer: asyncio.StreamWriter, data) -> None:
        text = data if isinstance(data, str) else json.dumps(data)
        event = f"data: {text}\n\n".encode()
        writer.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
        await writer.drain()

    @staticmethod
    async def _send(writer: asyncio.StreamWriter, status: int, payload,
                    content_type: str = "application/json") -> None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        writer.write(f"HTTP/1.1 {status} {_REASONS[status]}\r\nContent-Type: {content_type}\r\n"
                     f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        await writer.drain()

    def _completion(self, count: int, usage: dict) -> dict:
        text = "".join(f"tok{index} " for index in range(count))
        return {"id": "chatcmpl-fake", "object": "chat.completion", "model": self.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "length"}],
                "usage": usage}

    def _delta(self, content: Optional[str], *, finish: Optional[str] = None) -> dict:
        delta = {"content": content} if content is not None else {}
        return {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": self.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


class FakeEngineCommand(Command):
    """Runs a :class:`FakeEngineServer` until it is stopped."""

    name = "fake-engine"
    help = "an engine with no model behind it (tests and conformance runs)"
    homed = False

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--model", default="fake")
        parser.add_argument("--load-seconds", type=float, default=0.0)
        parser.add_argument("--tokens", type=int, default=8,
                            help="tokens per reply when the request sets no max_tokens")
        parser.add_argument("--tokens-per-s", type=float, default=0.0,
                            help="tokens a second per request (0: as fast as it can)")
        parser.add_argument("--kv-events", default="", metavar="ENDPOINT",
                            help="publish its prefix cache's KV events, as vLLM does, to this "
                                 "tcp:// endpoint (with --kv-blocks)")
        parser.add_argument("--kv-blocks", type=int, default=0,
                            help="its prefix cache's size in blocks (0: no prefix cache)")
        parser.add_argument("--block-tokens", type=int, default=16)
        parser.add_argument("--prefill-ms-per-token", type=float, default=0.0,
                            help="what each uncached prompt token costs before the first one")
        parser.add_argument("--tokenizer", default="", metavar="DIR",
                            help="tokenise with the tokenizer.json and chat template in DIR "
                                 "(the [kv] extra)")

    def run(self, args: argparse.Namespace) -> int:
        server = FakeEngineServer(model=args.model, host=args.host, port=args.port,
                                  load_seconds=args.load_seconds, tokens=args.tokens,
                                  tokens_per_s=args.tokens_per_s, kv_events=args.kv_events,
                                  kv_blocks=args.kv_blocks, block_tokens=args.block_tokens,
                                  prefill_ms_per_token=args.prefill_ms_per_token,
                                  tokenizer=args.tokenizer)
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(server.serve())
        return 0
