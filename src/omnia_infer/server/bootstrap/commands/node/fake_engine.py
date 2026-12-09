"""``omnia-infer fake-engine``: an engine with no model behind it, for a cluster with no GPU (§5.6)
and for the agent's conformance run (D16): it answers what an engine's replica answers, with
deterministic tokens at a set rate.

Holds: ``FakeEngineServer`` (the engine: one asyncio loop, the stdlib only) and
``FakeEngineCommand``.

It serves ``GET /health`` (503 until ``--load-seconds`` have passed, then 200), ``GET /metrics``
(vLLM's running/waiting/KV gauges, from the requests it holds), ``GET /v1/models`` and
``POST /v1/chat/completions`` (``max_tokens`` tokens, or ``--tokens``; streamed as SSE when
asked), over HTTP/1.1 with keep-alive. It is never in the catalog and never listed by
``/admin/engines``: an agent runs it only when a launch names it.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import time
from typing import Optional

from omnia_infer.server.bootstrap.commands.base import Command

#: The KV cache one request takes, as a share: the gauge follows the requests held.
_KV_PER_REQUEST = 1 / 16
_REASONS = {200: "OK", 404: "Not Found", 503: "Service Unavailable"}


class FakeEngineServer:
    """One replica's engine, as seen from outside."""

    def __init__(self, *, model: str = "fake", host: str = "127.0.0.1", port: int = 0,
                 load_seconds: float = 0.0, tokens: int = 8, tokens_per_s: float = 0.0) -> None:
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

    @property
    def ready(self) -> bool:
        return time.monotonic() - self._began >= self.load_seconds

    async def serve(self, started: Optional[asyncio.Event] = None) -> None:
        """Serve until cancelled; ``started`` is set once it listens (:attr:`port` then holds
        the port it got)."""
        server = await asyncio.start_server(self._connection, self.host, self.port)
        self.port = server.sockets[0].getsockname()[1]
        if started is not None:
            started.set()
        async with server:
            await server.serve_forever()

    async def _connection(self, reader: asyncio.StreamReader,
                          writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                request = await self._request(reader)
                if request is None:
                    break
                await self._answer(writer, *request)
        except (ConnectionError, asyncio.IncompleteReadError, ValueError):
            pass
        finally:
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
        else:
            await self._send(writer, 404, {"error": {"message": "not found"}})

    def metrics(self) -> str:
        """vLLM's three load gauges, as its ``/metrics`` names them."""
        labels = f'{{model_name="{self.model}"}}'
        return (f"# TYPE vllm:num_requests_running gauge\n"
                f"vllm:num_requests_running{labels} {float(self.running)}\n"
                f"# TYPE vllm:num_requests_waiting gauge\n"
                f"vllm:num_requests_waiting{labels} 0.0\n"
                f"# TYPE vllm:kv_cache_usage_perc gauge\n"
                f"vllm:kv_cache_usage_perc{labels} {min(1.0, self.running * _KV_PER_REQUEST)}\n")

    async def _chat(self, writer: asyncio.StreamWriter, request: dict) -> None:
        count = int(request.get("max_tokens") or self.tokens)
        gap = 1.0 / self.tokens_per_s if self.tokens_per_s > 0 else 0.0
        self.running += 1
        try:
            if not request.get("stream"):
                await asyncio.sleep(gap * count)
                await self._send(writer, 200, self._completion(count))
                return
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                         b"Transfer-Encoding: chunked\r\n\r\n")
            for index in range(count):
                await asyncio.sleep(gap)
                await self._chunk(writer, self._delta(f"tok{index} "))
            await self._chunk(writer, self._delta(None, finish="length"))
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

    def _completion(self, count: int) -> dict:
        text = "".join(f"tok{index} " for index in range(count))
        return {"id": "chatcmpl-fake", "object": "chat.completion", "model": self.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "length"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": count,
                          "total_tokens": count + 1}}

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

    def run(self, args: argparse.Namespace) -> int:
        server = FakeEngineServer(model=args.model, host=args.host, port=args.port,
                                  load_seconds=args.load_seconds, tokens=args.tokens,
                                  tokens_per_s=args.tokens_per_s)
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(server.serve())
        return 0
