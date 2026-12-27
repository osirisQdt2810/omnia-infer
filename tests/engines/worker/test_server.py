"""What every engine-side worker does with a request before and after its kind's own part, and that
it ends with the gateway that launched it."""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.worker import server
from omnia_infer.engines.worker.server import Activity, RequestError, WorkerApi, as_json
from tests.helpers import posix_only


class Model:
    loaded = True


class EchoApi(WorkerApi):
    def routes(self):
        return {"POST /v1/echo": self.echo, "POST /v1/form": self.fields, "GET /v1/list": self.list}

    def echo(self, _headers, body):
        said = self.json_object(body)
        if "refuse" in said:
            raise RequestError(said["refuse"])
        return as_json({"heard": said, "of": 1 / said.get("divide", 1)})

    def fields(self, headers, body):
        return as_json(self.form(headers, body).fields)

    def list(self, _headers, _body):
        return 200, b"a, b", "text/plain"


@pytest.fixture
def ask():
    """``ask(method, path, body, **headers)`` of a server over an :class:`EchoApi`."""
    activity = Activity(clock=lambda: 0.0)
    api = EchoApi(Model())
    serving = server._Listener(("127.0.0.1", 0), server._make_handler(api, activity))
    threading.Thread(target=serving.serve_forever, daemon=True).start()

    def ask(method, path, body=b"", **headers):
        link = http.client.HTTPConnection("127.0.0.1", serving.server_port, timeout=10)
        try:
            link.request(method, path, body or None, headers)
            answer = link.getresponse()
            return answer.status, answer.read(), answer.getheader("Content-Type")
        finally:
            link.close()

    ask.api, ask.activity = api, activity
    yield ask
    serving.shutdown()
    serving.server_close()


def _said(answer) -> tuple[int, str]:
    status, body, kind = answer
    assert kind == "application/json"
    return status, json.loads(body)["error"]["message"]


def test_a_request_reaches_the_method_of_its_route(ask):
    assert ask("POST", "/v1/echo/?a=1", b'{"a": 1}') == (
        200, b'{"heard": {"a": 1}, "of": 1.0}', "application/json")
    assert ask("GET", "/v1/list") == (200, b"a, b", "text/plain")
    assert ask("GET", "/health/") == (200, b'{"ok": true}', "application/json")


def test_a_form_is_read_whatever_the_case_of_its_header(ask):
    kind, body = MultipartForm({"op": ["open"]}, {}).encode("b")
    for name in ("content-type", "Content-Type"):
        assert ask("POST", "/v1/form", body, **{name: kind})[1] == b'{"op": ["open"]}'
    assert _said(ask("POST", "/v1/form", b"op=open"))[0] == 400


def test_an_engine_that_is_sent_json_starts_without_the_reader_of_forms():
    """Its parser is 2 ms of a start, and three kinds of seven never read a form."""
    source = str(Path(server.__file__).resolve().parents[3])
    said = subprocess.run(
        [sys.executable, "-c", "import sys, omnia_infer.engines.worker.run; "
         "print('omnia_infer.core.multipart_form' in sys.modules)"],
        capture_output=True, text=True, check=True, env={**os.environ, "PYTHONPATH": source})
    assert said.stdout.strip() == "False"


@pytest.mark.parametrize("method, path, body, status, said", [
    ("GET", "/v1/echo", b"", 400, "no route for GET /v1/echo"),
    ("POST", "/v1/shout", b"{}", 400, "no route for POST /v1/shout"),
    ("POST", "/v1/echo", b"{", 400, "the request body must be JSON"),
    ("POST", "/v1/echo", b"[1]", 400, "the request body must be a JSON object"),
    ("POST", "/v1/echo", b'{"refuse": "too loud"}', 400, "too loud"),
    ("POST", "/v1/echo", b'{"divide": 0}', 500, "ZeroDivisionError: division by zero")])
def test_what_cannot_be_served_is_refused_and_says_why(ask, method, path, body, status, said):
    assert _said(ask(method, path, body)) == (status, said)


@pytest.mark.parametrize("words, told", [
    ("[Errno 2] No such file or directory: '/Users/learner/My Models/vi/a b.onnx'",
     "[Errno 2] No such file or directory: 'a b.onnx'"),
    ("[Errno 2] No such file or directory: 'C:\\\\Users\\\\learner\\\\a.onnx'",
     "[Errno 2] No such file or directory: 'a.onnx'"),
    ("cannot load /srv/models/a.onnx (see file:///srv/models/README), C:\\models\\b.onnx",
     "cannot load a.onnx (see file:README), b.onnx"),
    ("fetch https://example.org/a/b.onnx, ./here/c or ~/d/e; and/or 1/2/3 of image/png",
     None),
    ("no route for POST /v1/images/generations", None)])
def test_a_client_is_told_of_a_file_by_its_name_only(ask, words, told):
    """The folders are this machine's business, and the log has them."""
    refused = json.dumps({"refuse": words}).encode()
    assert _said(ask("POST", "/v1/echo", refused)) == (400, told or words)


def test_what_fails_unforeseen_is_in_the_log_with_its_trace(ask, capfd):
    ask("POST", "/v1/echo", b'{"divide": 0}')
    log = capfd.readouterr().err
    assert "POST /v1/echo failed" in log and 'test_server.py", line' in log
    assert "ZeroDivisionError: division by zero" in log


@pytest.mark.parametrize("length", ["many", "-1", str(256 * 1024 * 1024 + 1)])
def test_a_body_of_unknown_or_absurd_length_is_not_read(ask, length):
    assert _said(ask("POST", "/v1/echo", **{"Content-Length": length})) == (
        411, "a Content-Length header is required")


def test_until_the_model_has_loaded_every_route_says_so(ask):
    ask.api.worker.loaded = False
    for method, path in (("GET", "/health"), ("GET", "/v1/list"), ("POST", "/v1/echo"),
                         ("POST", "/v1/shout")):
        assert _said(ask(method, path)) == (503, "the model is still loading")


def test_asking_after_its_health_keeps_no_worker_from_idling(ask):
    moved = iter((5.0, 9.0))
    ask.activity._clock = lambda: next(moved)
    ask("GET", "/health")
    assert ask.activity._last == 0.0
    ask("GET", "/v1/list")
    assert ask.activity._last == 5.0


def test_a_start_does_not_ask_the_dns_for_this_machine_s_name(monkeypatch):
    """Python's own server does, and a network without an answer makes a model wait for it."""
    monkeypatch.setattr(socket, "getfqdn", lambda *_host: pytest.fail("asked the DNS"))
    monkeypatch.setattr(server, "exit_with_parent", lambda: None)
    served = []
    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", lambda self: served.append(
        (self.server_name, self.server_port) == self.server_address))
    server.WorkerServer(EchoApi(Model()), server.WorkerArgs("127.0.0.1", 0, 0.0)).serve_forever()
    assert served == [True]


def test_it_stays_while_its_parent_does_and_exits_once_that_changes():
    parents, codes = [7, 7, 7, 1], []
    watch = server.exit_with_parent(7, exit_now=codes.append, sleep=lambda _s: None,
                                    parent_now=lambda: parents.pop(0))
    watch.join(5)
    assert codes == [0] and parents == []


@posix_only
def test_a_worker_whose_gateway_is_killed_outright_ends_by_itself():
    """The real thing: a launcher with a worker in a session of its own is SIGKILLed."""
    worker = textwrap.dedent("""
        import functools
        from omnia_infer.engines.worker import server
        server.exit_with_parent = functools.partial(server.exit_with_parent, interval=0.1)
        args = server.WorkerArgs("127.0.0.1", 0, 0.0)
        server.WorkerServer(None, args).serve_forever()
    """)
    launcher = textwrap.dedent(f"""
        import subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", {worker!r}], start_new_session=True)
        print(child.pid, flush=True)
        time.sleep(60)
    """)
    with subprocess.Popen([sys.executable, "-c", launcher], stdout=subprocess.PIPE,
                          text=True) as parent:
        try:
            pid = int(parent.stdout.readline())
            time.sleep(1.0)
            os.kill(pid, 0)  # it runs
        finally:
            parent.kill()

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(pid, 9)
    raise AssertionError("the worker outlived its gateway")
