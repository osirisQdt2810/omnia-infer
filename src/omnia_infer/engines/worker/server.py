"""The stdlib HTTP front every engine-side worker shares, and what its ``main()`` takes.

    WorkerArgs     the host/port/idle-exit flags every worker takes
    RequestError   a request a worker refuses (bad input); answered 400 with the message
    WorkerApp      the Protocol :class:`WorkerServer` routes a request to
    Activity       when the worker last finished a request (idle exit)
    WorkerServer   ``/health``, routes, idle exit, exit with its parent (POSIX)
    retitle()      a neutral process title on a shared box (``setproctitle``, where installed)

ENGINE-SIDE code runs inside an engine's own venv, which has none of the gateway's own
dependencies (FastAPI, uvicorn) installed — only the stdlib, ``omnia_infer.client``,
``omnia_infer.core.multipart_form``, ``omnia_infer.engines.worker`` and the engine's own packages
(§2.2). So every worker speaks HTTP through the stdlib's own ``http.server``.

The box is shared, and every user on it can read every process's command line (``ps``, and the
process column of ``nvidia-smi``): ``setproctitle`` rewrites it in place. Windows has no command
line to rewrite, and the package is not installed there, so the engine then runs untitled.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional, Protocol

try:
    from setproctitle import setproctitle
except ImportError:  # Windows: not installed there
    setproctitle = None

#: The process that launched this one, read before a model is loaded (:func:`exit_with_parent`).
_PARENT = os.getppid()


@dataclasses.dataclass(frozen=True)
class WorkerArgs:
    host: str
    port: int
    idle_exit_seconds: float

    @classmethod
    def parser(cls, description: str) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--idle-exit", type=float, default=0.0, dest="idle_exit_seconds",
                           help="exit after this many idle seconds (0: never)")
        return parser

    @classmethod
    def from_namespace(cls, namespace: argparse.Namespace) -> "WorkerArgs":
        return cls(namespace.host, namespace.port, namespace.idle_exit_seconds)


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


def exit_with_parent(parent: int = _PARENT, *, exit_now: Callable[[int], None] = os._exit,
                     parent_now: Callable[[], int] = os.getppid, interval: float = 2.0,
                     sleep: Callable[[float], None] = time.sleep) -> threading.Thread:
    """Exit once ``parent``, the process that launched this worker, is gone.

    A gateway killed outright stops nothing, and on POSIX a worker has a session of its own: it
    would stay, its model loaded, until the next reboot. The orphan is given to another process
    (``init``, a user's service manager), so its parent's id changes. ``parent`` was read as this
    module was imported: one that died while the model loaded counts too.
    """

    def watch() -> None:
        while parent_now() == parent:
            sleep(interval)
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
    """Serves ``app`` until its parent is gone (POSIX; on Windows the parent's job object ends
    it), the idle timeout passes, or the process is killed."""

    def __init__(self, app: WorkerApp, args: WorkerArgs) -> None:
        self.app = app
        self.args = args
        self.activity = Activity()

    def serve_forever(self) -> None:
        if os.name == "posix":
            exit_with_parent()
        if self.args.idle_exit_seconds > 0:
            exit_when_idle(self.activity, self.args.idle_exit_seconds)
        server = ThreadingHTTPServer((self.args.host, self.args.port),
                                     _make_handler(self.app, self.activity))
        try:
            server.serve_forever()
        finally:
            server.server_close()


def retitle(title: str) -> None:
    if setproctitle is not None:
        setproctitle(title)
