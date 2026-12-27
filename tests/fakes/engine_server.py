"""``FakeEngineServer``: what a replica's engine looks like from outside, stdlib only.

It answers ``/health`` (503 until its load time has passed, then 200), ``/metrics`` (vLLM's
running/waiting/KV gauges, from the requests it holds), ``/echo`` (the request's path and
headers, as JSON, for a test of what reaches an engine), ``/v1/models`` and
``/v1/chat/completions`` (deterministic tokens, streamed or not). Its ``gate`` holds every chat
request while it is cleared, so a test can see one in flight; ``cancelled`` counts the streams
whose client went away before their end. Usable in a thread (a context
manager) or as a process: ``python -m tests.fakes.engine_server --port N --model ID``.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler
from typing import Optional, Sequence

from tests.fakes.listener import Listener

#: The KV cache one request takes, as a share: the gauge follows the requests held.
_KV_PER_REQUEST = 1 / 16


class FakeEngineServer:
    def __init__(self, *, model: str = "fake", port: int = 0, load_seconds: float = 0.0,
                 tokens: int = 8, delay: float = 0.0) -> None:
        self.model = model
        self.load_seconds = load_seconds
        self.tokens = tokens
        self.delay = delay
        #: Cleared: every chat request waits here, in flight, until it is set again.
        self.gate = threading.Event()
        self.gate.set()
        self.running = 0
        #: Streams whose client went away before their last chunk.
        self.cancelled = 0
        self._lock = threading.Lock()
        self._began = time.monotonic()
        self._server = Listener(("127.0.0.1", port), self._handler())
        self._server.daemon_threads = True

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def ready(self) -> bool:
        return time.monotonic() - self._began >= self.load_seconds

    def __enter__(self) -> FakeEngineServer:
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_exc) -> None:
        self.gate.set()
        self._server.shutdown()
        self._server.server_close()

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def metrics(self) -> str:
        """vLLM's three load gauges, as its ``/metrics`` names them."""
        labels = f'{{model_name="{self.model}"}}'
        return (f"# TYPE vllm:num_requests_running gauge\n"
                f"vllm:num_requests_running{labels} {float(self.running)}\n"
                f"# TYPE vllm:num_requests_waiting gauge\n"
                f"vllm:num_requests_waiting{labels} 0.0\n"
                f"# TYPE vllm:kv_cache_usage_perc gauge\n"
                f"vllm:kv_cache_usage_perc{labels} {min(1.0, self.running * _KV_PER_REQUEST)}\n")

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802 - the stdlib's name
                if self.path == "/health":
                    self._json(200 if server.ready else 503, {"ready": server.ready})
                elif self.path == "/metrics":
                    self._send(200, server.metrics().encode(), "text/plain; version=0.0.4")
                elif self.path == "/v1/models":
                    self._json(200, {"object": "list",
                                     "data": [{"id": server.model, "object": "model"}]})
                else:
                    self._json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:  # noqa: N802 - the stdlib's name
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path.startswith("/echo"):
                    self._json(200, {"path": self.path, "headers": {
                        k.lower(): v for k, v in self.headers.items()}})
                    return
                if self.path != "/v1/chat/completions":
                    self._json(404, {"error": {"message": "not found"}})
                    return
                request = json.loads(body or b"{}")
                count = int(request.get("max_tokens") or server.tokens)
                with server._lock:
                    server.running += 1
                try:
                    server.gate.wait()
                    if request.get("stream"):
                        try:
                            self._stream(count)
                        except ConnectionError:  # reset, aborted (Windows), broken pipe
                            with server._lock:
                                server.cancelled += 1
                    else:
                        time.sleep(server.delay * count)
                        self._json(200, server._completion(count))
                finally:
                    with server._lock:
                        server.running -= 1

            def _stream(self, count: int) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for index in range(count):
                    time.sleep(server.delay)
                    self._chunk(server._delta(f"tok{index} "))
                self._chunk(server._delta(None, finish="length"))
                self._chunk("[DONE]")
                self.wfile.write(b"0\r\n\r\n")

            def _chunk(self, data) -> None:
                text = data if isinstance(data, str) else json.dumps(data)
                event = f"data: {text}\n\n".encode()
                self.wfile.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
                self.wfile.flush()

            def _json(self, status: int, payload: dict) -> None:
                self._send(status, json.dumps(payload).encode(), "application/json")

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return Handler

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


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tests.fakes.engine_server")
    parser.add_argument("--owner", help="the test run it belongs to (tests/conftest.py)")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="fake")
    parser.add_argument("--load-seconds", type=float, default=0.0)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--delay", type=float, default=0.0)
    args = parser.parse_args(argv)
    FakeEngineServer(model=args.model, port=args.port, load_seconds=args.load_seconds,
                     tokens=args.tokens, delay=args.delay).serve_forever()


if __name__ == "__main__":
    main()
