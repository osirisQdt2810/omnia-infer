"""``FakeStreamingEngine``: an OpenAI-compatible chat endpoint on a loopback port, stdlib only,
that streams the way vLLM does: a role-only first event, one event per token at a fixed delay,
a usage event, then ``[DONE]`` — chunked, on a kept-alive connection.

It streams the request's ``max_tokens`` tokens (``tokens`` when it names none). Its other
modes: ``status`` (an error body with ``error_code``, as the gateway's own refusals look),
``no_usage`` (no usage event), ``error_midstream`` (an error event after the first token),
``drop_idle`` (it closes each connection after its reply without saying so: a stale socket).
It records each request's headers and how many connections it accepted.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler

from tests.fakes.listener import Listener


class FakeStreamingEngine:
    def __init__(self, *, tokens: int = 8, delay: float = 0.0, status: int = 200,
                 error_code: str = "queue_full", no_usage: bool = False,
                 error_midstream: bool = False, reasoning: bool = False,
                 drop_idle: bool = False) -> None:
        self.tokens = tokens
        self.delay = delay
        self.status = status
        self.error_code = error_code
        self.no_usage = no_usage
        self.error_midstream = error_midstream
        self.reasoning = reasoning
        self.drop_idle = drop_idle
        self.received: list[dict[str, str]] = []
        self.connections = 0
        self._lock = threading.Lock()
        self._server = Listener(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> FakeStreamingEngine:
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_exc) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _handler(self):
        engine = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                super().setup()
                with engine._lock:
                    engine.connections += 1

            def do_POST(self) -> None:  # noqa: N802 - http.server's own name
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with engine._lock:
                    engine.received.append({k.lower(): v for k, v in self.headers.items()})
                if engine.status != 200:
                    said = json.dumps({"error": {"message": "no", "type": engine.error_code,
                                                 "code": engine.error_code}}).encode()
                    self.send_response(engine.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(said)))
                    self.end_headers()
                    self.wfile.write(said)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                count = int(body.get("max_tokens") or engine.tokens)
                self._event({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
                key = "reasoning_content" if engine.reasoning else "content"
                for n in range(count):
                    if engine.delay:
                        time.sleep(engine.delay)
                    if engine.error_midstream and n == 1:
                        self._event({"error": {"message": "engine died", "code": "engine_error"}})
                        break
                    self._event({"choices": [{"delta": {key: f"t{n} "}}]})
                if not engine.no_usage and not engine.error_midstream:
                    self._event({"choices": [], "usage": {"completion_tokens": count}})
                self._chunk(b"data: [DONE]\n\n")
                self._chunk(b"")
                self.close_connection = engine.drop_idle

            def _event(self, event: dict) -> None:
                self._chunk(b"data: " + json.dumps(event).encode() + b"\n\n")

            def _chunk(self, data: bytes) -> None:
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            def log_message(self, *_args) -> None:
                return

        return Handler
