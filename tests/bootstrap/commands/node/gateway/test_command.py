"""``omnia-infer gateway``: one gateway worker process (0.18), run for real against a supervisor's
channel and control listener in this loop: its argv, its secret taken from the environment, and
its exit codes (2 refused, 0 drained, 0 once its supervisor is gone)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest

import omnia_infer
from omnia_infer.bootstrap.commands.node.gateway.command import GatewayWorkerProcess
from omnia_infer.bootstrap.listener import SideListener
from omnia_infer.coordinator.agents.listener.app import AgentApp
from omnia_infer.coordinator.agents.listener.control import AgentControl, RunSecret
from omnia_infer.coordinator.gateways.channel import GatewayChannel
from omnia_infer.coordinator.publisher import RoutePublisher
from omnia_infer.core.contracts.gateway.messages import Welcome
from omnia_infer.core.home import GatewaySettings, HomeLayout
from omnia_infer.gateway.workers import GatewayWorkerSelector
from omnia_infer.gateway.workers.base import SECRET_ENV, GatewayWorker
from omnia_infer.gateway.workers.fleet import GatewayWorkerSpec
from omnia_infer.gateway.workers.handoff import SharedListener

pytestmark = [pytest.mark.timeout(120),
              pytest.mark.skipif(os.name == "nt", reason="the descriptor handoff is POSIX's; "
                                 "the Windows leg shares the socket through the fleet")]
SECRET = "run-secret"


class Broker:
    def forget(self, worker_id):
        return 0


class Supervisor:
    """A supervisor's two listeners, in this loop: the channel and the control app."""

    def __init__(self, home: Path, secret: str = SECRET) -> None:
        self.home = home
        control = AgentControl(None, RunSecret(SECRET))
        self.routes = RoutePublisher({}, epoch=3)
        control.serve_routes(self.routes)
        self.control = SideListener(AgentApp(control).build(), host="127.0.0.1", port=0)
        self.channel = GatewayChannel(Broker(), None, secret, version=omnia_infer.__version__,
                                      welcome=self._welcome)
        self.listener = SharedListener.bind("127.0.0.1", 0)
        self.control_url = ""
        self.process = None

    def _welcome(self, pid: int) -> Welcome:
        return Welcome(3, False, "", self.control_url, "http://127.0.0.1:9", "")

    async def start(self, *, secret: str = SECRET) -> None:
        self.control_url = f"http://127.0.0.1:{await self.control.start()}"
        port = await self.channel.start()
        worker = GatewayWorkerSelector(HomeLayout(self.home), omnia_infer.__version__).select(
            GatewaySettings())
        argv = worker.command_line(
            GatewayWorkerSpec("gw-0"), channel=f"127.0.0.1:{port}", control=self.control_url,
            admin="http://127.0.0.1:9", home=self.home, fd=self.listener.inherit_fd())
        env = {**os.environ, SECRET_ENV: secret}
        self.process = await asyncio.create_subprocess_exec(
            *argv, env=env, pass_fds=(self.listener.inherit_fd(),),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)

    async def exit_code(self) -> int:
        return await asyncio.wait_for(self.process.wait(), 60)

    async def stop(self) -> None:
        if self.process is not None and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()
        await self.channel.stop()
        self.routes.close()  # a watch still waiting is answered now
        await self.control.stop()
        self.listener.close()


async def _until(done) -> None:
    deadline = time.monotonic() + 60
    while not done():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.02)


class _Started(GatewayWorker):
    """A worker that is only its command line."""

    implementation = "test"

    def __init__(self, *prefix: str) -> None:
        self.prefix = prefix

    def executable(self) -> list[str]:
        return list(self.prefix)


def test_its_argv_names_its_supervisor_and_never_the_secret(tmp_path):
    argv = _Started(sys.executable, "-m", "omnia_infer").command_line(
        GatewayWorkerSpec("gw-2"), channel="127.0.0.1:1", control="http://c", admin="http://a",
        home=tmp_path, fd=7)
    assert argv[:3] == [sys.executable, "-m", "omnia_infer"]
    assert argv[3:] == ["gateway", "--worker-id", "gw-2", "--channel", "127.0.0.1:1",
                        "--control", "http://c", "--admin", "http://a", "--home",
                        str(tmp_path), "--listen-fd", "7"]
    assert _Started("/opt/gateway").command_line(GatewayWorkerSpec("gw-0"), channel="c",
                                                 control="c", admin="a", home=tmp_path,
                                                 fd=None) == [
        "/opt/gateway", "gateway", "--worker-id", "gw-0", "--channel", "c", "--control", "c",
        "--admin", "a", "--home", str(tmp_path)]


async def test_a_worker_with_no_secret_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv(SECRET_ENV, raising=False)
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "omnia_infer", "gateway", "--worker-id", "gw-0", "--channel",
        "127.0.0.1:1", "--control", "http://c", "--admin", "http://a", "--home", str(tmp_path),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    out, _err = await process.communicate()
    assert process.returncode == 2 and json.loads(out)["code"] == "gateway_secret"


async def test_a_worker_the_supervisor_refuses_exits_2(tmp_path):
    supervisor = Supervisor(tmp_path, secret="another")
    try:
        await supervisor.start()
        assert await supervisor.exit_code() == 2
        out = await supervisor.process.stdout.read()
        assert json.loads(out)["code"] == "gateway_refused"
    finally:
        await supervisor.stop()


async def test_a_drained_worker_says_bye_and_exits_0(tmp_path):
    supervisor = Supervisor(tmp_path)
    try:
        await supervisor.start()
        await _until(lambda: supervisor.channel.ready() == {"gw-0"})
        session = supervisor.channel._sessions["gw-0"]
        supervisor.channel.drain_all()
        assert await supervisor.exit_code() == 0
        assert session.said_bye
    finally:
        await supervisor.stop()


async def test_a_worker_whose_supervisor_is_gone_exits_0(tmp_path):
    supervisor = Supervisor(tmp_path)
    try:
        await supervisor.start()
        await _until(lambda: supervisor.channel.ready() == {"gw-0"})
        await supervisor.channel.stop()
        assert await supervisor.exit_code() == 0
    finally:
        await supervisor.stop()


async def test_a_worker_run_in_process_serves_health_relays_the_rest_and_drains(tmp_path):
    """The worker's composition root in this loop: ``/health`` served by its own app, any
    other request relayed to the admin URL its welcome names, then drained: 0."""
    from fastapi import FastAPI

    from omnia_infer.bootstrap.commands.node.gateway.command import GatewayWorkerProcess
    from omnia_infer.core.home import HomeLayout

    admin_app = FastAPI()
    admin_app.add_api_route("/v1/models", lambda: {"data": [], "object": "list"},
                            methods=["GET"])
    admin = SideListener(admin_app, host="127.0.0.1", port=0)
    supervisor = Supervisor(tmp_path)
    supervisor.control_url = f"http://127.0.0.1:{await supervisor.control.start()}"
    admin_url = f"http://127.0.0.1:{await admin.start()}"
    supervisor._welcome = lambda pid: Welcome(3, True, "", supervisor.control_url, admin_url,
                                              "")
    supervisor.channel._welcome = supervisor._welcome
    port = await supervisor.channel.start()
    process = GatewayWorkerProcess(worker_id="gw-0", channel=f"127.0.0.1:{port}",
                                   control="http://unused", admin="http://unused",
                                   home=HomeLayout(tmp_path), secret=SECRET,
                                   listen_fd=os.dup(supervisor.listener.inherit_fd()))
    running = asyncio.ensure_future(process._run())
    try:
        await _until(lambda: supervisor.channel.ready() == {"gw-0"})
        import httpx

        url = f"http://127.0.0.1:{supervisor.listener.port}"
        async with httpx.AsyncClient(base_url=url, timeout=30) as client:
            health = await client.get("/health")
            assert health.status_code == 200 and health.json()["status"] == "ok"
            assert (await client.get("/v1/models")).json() == {"data": [], "object": "list"}
        families = await supervisor.channel.families()
        assert any(f.name == "omnia_infer_gateway_worker_requests_total"
                   for f in families[0].families)
        supervisor.channel.drain_all()
        assert await asyncio.wait_for(running, 60) == 0
    finally:
        running.cancel()
        await admin.stop()
        await supervisor.stop()


async def test_a_worker_going_reports_what_its_last_requests_spent(monkeypatch, caplog):
    """Review: a request ended after the last periodic flush is reported before the worker
    goes; a report that fails, or hangs, is bounded and said."""
    worker = GatewayWorkerProcess.__new__(GatewayWorkerProcess)
    worker.worker_id = "gw-1"
    monkeypatch.setattr(GatewayWorkerProcess, "last_report_seconds", 0.2)

    class Quota:
        def __init__(self, behaviour) -> None:
            self.behaviour, self.flushed = behaviour, 0

        async def flush(self) -> None:
            self.flushed += 1
            if self.behaviour == "fail":
                raise ConnectionError("the ledger is gone")
            if self.behaviour == "hang":
                await asyncio.sleep(60)

    for behaviour in ("ok", "fail", "hang"):
        quota = Quota(behaviour)
        await asyncio.wait_for(worker._last_report(quota), 5)
        assert quota.flushed == 1
    assert sum("last usage report failed" in r.message for r in caplog.records) == 2


async def test_an_accept_that_fails_on_the_shared_socket_ends_the_worker_with_exit_4(tmp_path,
                                                                                       capsys):
    """A planted "Accept failed on a socket" (asyncio closes the worker's copy then, so it
    takes no more connections): the worker finishes and exits 4, for the supervisor to bind
    the socket again; any other loop error is the default handler's."""
    from omnia_infer.core.home import HomeLayout

    supervisor = Supervisor(tmp_path)
    supervisor.control_url = f"http://127.0.0.1:{await supervisor.control.start()}"
    port = await supervisor.channel.start()
    process = GatewayWorkerProcess(worker_id="gw-0", channel=f"127.0.0.1:{port}",
                                   control="http://unused", admin="http://unused",
                                   home=HomeLayout(tmp_path), secret=SECRET,
                                   listen_fd=os.dup(supervisor.listener.inherit_fd()))
    running = asyncio.ensure_future(process._run())
    try:
        await _until(lambda: supervisor.channel.ready() == {"gw-0"})
        loop = asyncio.get_running_loop()
        loop.call_exception_handler({"message": "Accept failed on a socket",
                                     "exception": OSError(64, "the network name is gone")})
        assert await asyncio.wait_for(running, 60) == 4
        assert json.loads(capsys.readouterr().out)["code"] == "gateway_listener_lost"
    finally:
        running.cancel()
        asyncio.get_running_loop().set_exception_handler(None)
        await supervisor.stop()


def test_any_other_loop_error_goes_to_the_default_handler():
    worker = GatewayWorkerProcess.__new__(GatewayWorkerProcess)
    worker.worker_id, worker.listener_lost, worker._server = "gw-0", False, None
    seen = []

    class Loop:
        def default_exception_handler(self, context):
            seen.append(context["message"])

    worker.loop_failed(Loop(), {"message": "Task exception was never retrieved"})
    assert seen == ["Task exception was never retrieved"] and not worker.listener_lost


def test_an_accept_failing_once_it_drains_is_expected_not_a_lost_listener():
    """It closed its own copy (Windows then reports the accept it had pending): it finishes and
    exits 0, not 4."""
    worker = GatewayWorkerProcess.__new__(GatewayWorkerProcess)
    worker.worker_id, worker.listener_lost, worker._server = "gw-0", False, None
    worker._draining = True
    worker.loop_failed(None, {"message": "Accept failed on a socket"})
    assert not worker.listener_lost


async def test_a_drain_told_before_uvicorn_started_stops_it_still():
    """Review: a Drain the channel replays while the worker waits for its first table settles
    before uvicorn has any listener: it must still stop it."""
    import uvicorn

    worker = GatewayWorkerProcess.__new__(GatewayWorkerProcess)
    worker._draining = False
    server = uvicorn.Server(uvicorn.Config(lambda scope, receive, send: None))
    await worker._settle(server)
    assert server.should_exit and worker._draining


class _WindowsError(OSError):
    """An ``OSError`` as Windows raises it, ``winerror`` set (absent elsewhere)."""

    def __init__(self, winerror):
        super().__init__(22, "accept failed")
        self.winerror = winerror


def _windows_worker(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    worker = GatewayWorkerProcess.__new__(GatewayWorkerProcess)
    worker.worker_id, worker.listener_lost, worker._draining = "gw-1", False, False

    class Server:
        should_exit = False

    worker._server = Server()
    return worker


def test_on_windows_the_expected_accept_failure_is_never_an_exit(monkeypatch):
    """There asyncio ties the shared socket to the first worker that accepts: every other
    worker's first accept fails ("WinError 87"); it serves on what it holds and never exits for
    it (the supervisor rebinds when any worker exits there)."""
    worker = _windows_worker(monkeypatch)
    worker.loop_failed(None, {"message": "Accept failed on a socket",
                              "exception": _WindowsError(87)})
    assert not worker.listener_lost and not worker._server.should_exit


def test_on_windows_any_other_accept_failure_exits_4(monkeypatch):
    """Review: the accepting worker's socket closed by another failure takes no more
    connections and still answers pings, so it must exit (the supervisor then rebinds)."""
    worker = _windows_worker(monkeypatch)
    worker.loop_failed(None, {"message": "Accept failed on a socket",
                              "exception": _WindowsError(10054)})
    assert worker.listener_lost and worker._server.should_exit
