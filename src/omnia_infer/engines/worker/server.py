"""The stdlib HTTP side every engine-side worker shares, and what its ``main()`` takes.

    WorkerArgs     the host/port/idle-exit flags every worker takes
    RequestError   a request a worker refuses (bad input); answered 400 with the message, a file
                   in it by its name only: the folders are this machine's business
    WorkerApi      one kind's routes: what each asks of the worker, and its reply
    Activity       when the worker last finished a request (idle exit)
    WorkerServer   ``/health``, a :class:`WorkerApi`'s routes once the model has loaded, idle
                   exit, exit with its parent (POSIX)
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

import abc
import argparse
import dataclasses
import json
import os
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

if TYPE_CHECKING:
    from omnia_infer.core.multipart_form import MultipartForm
    from omnia_infer.engines.worker.base import EngineWorker

try:
    from setproctitle import setproctitle
except ImportError:  # Windows: not installed there
    setproctitle = None

#: The folders of an absolute path, up to its last name: in quotes a name may have spaces. A web
#: address has none of this machine's, and a route of ours is no path.
_FOLDERS = re.compile(
    r"""(?<=['"])(?!/v1/)(?:[A-Za-z]:)?[\\/]+(?:[^\\/'"\n]+[\\/]+)+"""
    r"""|(?<![\w/\\.~])(?<!http:)(?<!https:)(?!/v1/)(?:[A-Za-z]:)?[\\/]+(?:[^\\/\s'"]+[\\/]+)+""")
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


#: What a request is answered with: a status, a body, its content type.
Reply = tuple[int, bytes, str]


class WorkerApi(abc.ABC):
    """One kind's HTTP side over its worker: a table of its routes, and a method for each. A
    method refuses a request with :class:`RequestError`; anything else it raises is a 500."""

    def __init__(self, worker: EngineWorker) -> None:
        self.worker = worker

    @abc.abstractmethod
    def routes(self) -> Mapping[str, Callable[[Mapping[str, str], bytes], Reply]]:
        """``"POST /v1/..."`` -> the method that answers it, given the headers and the body."""

    def ready(self) -> bool:
        """Whether the model has loaded: no route is asked before."""
        return self.worker.loaded

    def handle(self, method: str, path: str, headers: Mapping[str, str], body: bytes) -> Reply:
        answer = self.routes().get(f"{method} {path.rstrip('/')}")
        if answer is None:
            raise RequestError(f"no route for {method} {path}")
        return answer(headers, body)

    @staticmethod
    def json_object(body: bytes) -> dict[str, Any]:
        """The JSON object a request sent (none: an empty one)."""
        try:
            sent = json.loads(body or b"{}")
        except ValueError as exc:
            raise RequestError("the request body must be JSON") from exc
        if not isinstance(sent, dict):
            raise RequestError("the request body must be a JSON object")
        return sent

    @staticmethod
    def form(headers: Mapping[str, str], body: bytes) -> "MultipartForm":
        """The multipart form a request sent. The gateway forwards a header's name in the case
        its client wrote it in."""
        # Here, so that an engine that is sent JSON starts without the form's parser.
        from omnia_infer.core.multipart_form import FormError, MultipartForm

        content_type = next((v for k, v in headers.items() if k.lower() == "content-type"), "")
        try:
            return MultipartForm.parse(content_type, body)
        except FormError as exc:
            raise RequestError(str(exc)) from exc


def as_json(payload: Any, status: int = 200) -> Reply:
    return status, json.dumps(payload).encode("utf-8"), "application/json"


def _refusal(status: int, message: str) -> Reply:
    return as_json({"error": {"message": _FOLDERS.sub("", message)}}, status)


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


def _make_handler(api: WorkerApi, activity: Activity) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        #: A client that stalls mid-body must not wedge the worker (and pin the idle timer at
        #: zero) forever.
        timeout = 60

        def _reply(self, method: str) -> None:
            if self.path.rstrip("/") == "/health":
                self._send(*(as_json({"ok": True}) if api.ready() else self._loading()))
                return
            length = self._content_length()
            if length is None:
                self._send(*_refusal(411, "a Content-Length header is required"))
                return
            body = self.rfile.read(length) if method == "POST" else b""
            with activity:
                reply = self._answer(method, body)
            self._send(*reply)

        def _answer(self, method: str, body: bytes) -> Reply:
            if not api.ready():
                return self._loading()
            try:
                return api.handle(method, self.path.split("?", 1)[0], dict(self.headers), body)
            except RequestError as exc:
                return _refusal(400, str(exc))
            except Exception as exc:  # noqa: BLE001 - boundary: one clear message, its trace logged
                print(f"{method} {self.path} failed:", file=sys.stderr)
                traceback.print_exc()
                return _refusal(500, f"{type(exc).__name__}: {exc}")

        @staticmethod
        def _loading() -> Reply:
            return _refusal(503, "the model is still loading")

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


class _Listener(ThreadingHTTPServer):
    """The standard library's asks the DNS for this machine's name at every start. Nobody here uses
    the name, and where the DNS is slow a model would wait seconds for it."""

    def server_bind(self) -> None:
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class WorkerServer:
    """Serves ``api`` until its parent is gone (POSIX; on Windows the parent's job object ends
    it), the idle timeout passes, or the process is killed."""

    def __init__(self, api: WorkerApi, args: WorkerArgs) -> None:
        self.api = api
        self.args = args
        self.activity = Activity()

    def serve_forever(self) -> None:
        if os.name == "posix":
            exit_with_parent()
        if self.args.idle_exit_seconds > 0:
            exit_when_idle(self.activity, self.args.idle_exit_seconds)
        server = _Listener((self.args.host, self.args.port),
                           _make_handler(self.api, self.activity))
        try:
            server.serve_forever()
        finally:
            server.server_close()


def retitle(title: str) -> None:
    if setproctitle is not None:
        setproctitle(title)
