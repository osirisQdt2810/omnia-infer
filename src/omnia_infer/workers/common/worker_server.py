"""``WorkerServer``: the stdlib HTTP front shared by every engine-side worker.

ENGINE-SIDE code runs inside an engine's own venv, which has none of the gateway's own
dependencies (FastAPI, uvicorn) installed — only ``stdlib``, ``forms``, ``workers.*``,
``omnia_infer_client`` and the engine's own packages (§2.2). So every worker speaks HTTP through
the stdlib's own ``http.server``, as Omnia's ``kokoro_server.py``/``speech_server.py`` already
did; this module is that pattern, generalised once.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional, Protocol

from omnia_infer.workers.common.worker_args import WorkerArgs


class RequestError(ValueError):
    """A request this worker refuses (bad input); answered 400 with the message."""


class WorkerApp(Protocol):
    """What :class:`WorkerServer` routes a request to."""

    def ready(self) -> bool:
        """Whether ``/health`` should answer 200 (the model has finished loading)."""

    def handle(self, method: str, path: str, headers: dict, body: bytes
              ) -> tuple[int, bytes, str]:
        """``(status, body, content_type)`` for one request; never raises (caught by the
        handler's own boundary, which turns an uncaught exception into a 500)."""


class Activity:
    """When the worker last finished a request, and whether one is running (idle exit)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._busy = 0
        self._last = clock()

    def __enter__(self) -> "Activity":
        with self._lock:
            self._busy += 1
        return self

    def __exit__(self, *_exc: object) -> None:
        with self._lock:
            self._busy -= 1
            self._last = self._clock()

    def idle_seconds(self) -> float:
        with self._lock:
            return 0.0 if self._busy else self._clock() - self._last


def _error(message: str) -> dict:
    return {"error": {"message": message}}


def _make_handler(app: WorkerApp, activity: Activity) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        #: A client that stalls mid-body must not wedge the worker (and pin the idle timer at
        #: zero) forever.
        timeout = 60

        def _reply(self, method: str) -> None:
            if self.path.rstrip("/") == "/health":
                status, payload = (200, {"ok": True}) if app.ready() else (503, _error(
                    "the model is still loading"))
                self._send(status, json.dumps(payload).encode("utf-8"), "application/json")
                return
            length = self._content_length()
            if length is None:
                self._send(411, json.dumps(_error("a Content-Length header is required"))
                           .encode("utf-8"), "application/json")
                return
            body = self.rfile.read(length) if method == "POST" else b""
            with activity:
                try:
                    status, payload, content_type = app.handle(
                        method, self.path.split("?", 1)[0], dict(self.headers), body)
                except RequestError as exc:
                    status = 400
                    payload = json.dumps(_error(str(exc))).encode("utf-8")
                    content_type = "application/json"
                except Exception as exc:  # noqa: BLE001 - boundary: one clear message, no trace
                    status = 500
                    payload = json.dumps(_error(f"{type(exc).__name__}: {exc}")).encode("utf-8")
                    content_type = "application/json"
            self._send(status, payload, content_type)

        def _content_length(self) -> Optional[int]:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return None
            return length if 0 <= length <= 256 * 1024 * 1024 else None

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._reply("GET")

        def do_POST(self) -> None:
            self._reply("POST")

        def log_message(self, *_args: Any) -> None:
            return  # silent: a request log is the learner's own data

    return Handler


def exit_with_parent(stream=None, exit_now: Callable[[int], None] = os._exit) -> threading.Thread:
    """Exit once ``stream`` (the gateway's never-written stdin pipe) reaches EOF."""
    stream = stream if stream is not None else sys.stdin.buffer

    def watch() -> None:
        while stream.read(65536):
            pass
        exit_now(0)

    thread = threading.Thread(target=watch, name="worker-parent-watch", daemon=True)
    thread.start()
    return thread


def exit_when_idle(activity: Activity, seconds: float,
                   exit_now: Callable[[int], None] = os._exit, interval: float = 30.0,
                   sleep: Callable[[float], None] = time.sleep) -> threading.Thread:
    """Exit once no request has run for ``seconds``, freeing the resident model's memory."""

    def watch() -> None:
        while activity.idle_seconds() < seconds:
            sleep(interval)
        exit_now(0)

    thread = threading.Thread(target=watch, name="worker-idle-watch", daemon=True)
    thread.start()
    return thread


class WorkerServer:
    """Serves ``app`` until stdin closes, the idle timeout passes, or the process is killed."""

    def __init__(self, app: WorkerApp, args: WorkerArgs) -> None:
        self.app = app
        self.args = args
        self.activity = Activity()

    def serve_forever(self) -> None:
        if self.args.exit_with_parent:
            exit_with_parent()
        if self.args.idle_exit_seconds > 0:
            exit_when_idle(self.activity, self.args.idle_exit_seconds)
        server = ThreadingHTTPServer((self.args.host, self.args.port),
                                     _make_handler(self.app, self.activity))
        try:
            server.serve_forever()
        finally:
            server.server_close()
