"""The agent side of ``omnia.agent.v1``, run against an agent EXECUTABLE (D16's swap test): the
argv, environment and exits of ``contracts/omnia/agent/v1/PROCESS.md``, and the protocol, with
a coordinator in this process. The agent is whatever ``OMNIA_INFER_AGENT_COMMAND`` names (a JSON
argv prefix), else omnia-infer's own (``python -m omnia_infer``): the Python agent passes this
suite as an external process on Linux, macOS and Windows, and so must any other.

Its engines are ``omnia-infer fake-engine`` processes; its devices come from ``--fake-devices``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import statistics
import sys
import time
from pathlib import Path

import pytest

from omnia_infer.bootstrap.commands.node.agent.command import AgentCommand
from omnia_infer.coordinator.agents import AgentSpec
from omnia_infer.core.contracts.admission.refusals import DevicesInUse, InsufficientMemory
from omnia_infer.core.contracts.agent.messages import LoadOrder
from omnia_infer.core.contracts.agent.node import ReplicaStartFailed
from omnia_infer.core.contracts.agent.protocol import (
    AGENT_WIRE,
    SECRET_ENV,
    AgentPaths,
    PlaceCommand,
)
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.process.base import ProcessTree
from omnia_infer.core.process.loopback_port import LoopbackPort
from tests.fakes.coordinator import FakeCoordinator
from tests.helpers import free_port, gpu, until

LEASE, HEARTBEAT = 1.0, 0.2
#: How long a slow runner may take to start an agent (a Python interpreter, then its imports).
START = 60.0
AGENT_ID = "nvidia-x"
CARD = gpu(0, total=24000)
FOREIGN = dataclasses.replace(gpu(1, total=24000), owners_known=True, foreign_apps=1)


class Recorder:
    """The coordinator's app, recording every call it answers and adding fields no reader
    knows to every reply (they must be ignored); it can deliver a command again."""

    def __init__(self, app):
        self.app = app
        #: ``(seconds, path, body)`` of each call.
        self.calls: list[tuple[float, str, dict]] = []
        #: Every command it delivered, as sent.
        self.delivered: list[dict] = []
        #: Delivered again with the next batch (then cleared).
        self.again: list[dict] = []

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        body = b""
        more = True
        while more:
            message = await receive()
            body += message.get("body", b"")
            more = message.get("more_body", False)
        with contextlib.suppress(ValueError):
            self.calls.append((time.monotonic(), scope["path"], json.loads(body or b"{}")))

        async def replay():
            return {"type": "http.request", "body": body, "more_body": False}

        async def widened(message):
            if message["type"] == "http.response.body" and message.get("body"):
                try:
                    reply = json.loads(message["body"])
                except ValueError:
                    reply = None
                if isinstance(reply, dict):
                    self.delivered += reply.get("commands", [])
                    if scope["path"] == AgentPaths.POLL_COMMANDS and self.again:
                        reply["commands"] = [*self.again, *reply.get("commands", [])]
                        self.again = []
                    reply["field_from_the_future"] = {"x": [1, 2]}
                    for command in reply.get("commands", []):
                        command["priority_from_the_future"] = 3
                    message = {**message, "body": json.dumps(reply).encode()}
            elif message["type"] == "http.response.start":
                message = {**message, "headers": [(k, v) for k, v in message["headers"]
                                                  if k.lower() != b"content-length"]}
            await send(message)

        await self.app(scope, replay, widened)

    def events(self) -> list[tuple[str, str, int]]:
        return [(e["kind"], e.get("replica_id", ""), e.get("generation", 0))
                for _t, path, body in self.calls if path == AgentPaths.REPORT
                for e in body.get("events", [])]

    def report_times(self) -> list[float]:
        return [t for t, path, _body in self.calls if path == AgentPaths.REPORT]


@pytest.fixture
async def coordinator():
    made = []

    async def make(**kwargs):
        recorder = {}

        def wrap(app):
            recorder["app"] = Recorder(app)
            return recorder["app"]

        coordinator = FakeCoordinator(lease=LEASE, heartbeat=HEARTBEAT, poll=0.3, app_wrapper=wrap,
                                      **kwargs)
        coordinator.recorder = recorder["app"]
        await coordinator.start()
        made.append(coordinator)
        return coordinator

    yield make
    for coordinator in made:
        await coordinator.stop()


def _agent(tmp_path: Path, url: str, secret: str, devices=(CARD, FOREIGN), *extra: str):
    """The agent executable under test, started as PROCESS.md says (``extra`` flags last: a
    flag given twice takes its last value)."""
    listed = tmp_path / "devices.json"
    listed.write_text(json.dumps([AGENT_WIRE.encode(d) for d in devices]))
    argv = [*AgentCommand.command_line(AgentSpec(AGENT_ID, "nvidia"), url, home=tmp_path),
            "--fake-devices", str(listed), *extra]
    env = {**os.environ, SECRET_ENV: secret}
    with open(tmp_path / "agent.log", "ab") as log:
        return ProcessTree.for_platform().launch(argv, env=env, stdout=log, stderr=log)


def _can_ask_to_stop() -> bool:
    """Whether this process can ask an agent to stop: always on POSIX (SIGTERM); on Windows
    only with a console to send CTRL_BREAK through (PROCESS.md)."""
    if sys.platform != "win32":
        return True
    from omnia_infer.core.process.windows_job import WindowsJob

    return WindowsJob._shared_api().has_console()


async def _exits(tree: ProcessTree, within: float) -> int:
    assert await tree.exited(within=within), "the agent did not exit"
    await tree.gone(within=5.0)
    return tree.poll()


def _engine(port: int, replica_id: str = "m#1", generation: int = 1, device=None,
            **launch) -> tuple[LoadOrder, WorkerLaunch]:
    """A place of ``replica_id`` on an ``omnia-infer fake-engine`` serving ``port``."""
    order = LoadOrder(replica_id, device or CARD, model="m", generation=generation, port=port)
    argv = (sys.executable, "-m", "omnia_infer", "fake-engine", "--port", str(port), "--model",
            "m")
    fields = {"health_path": "/health", "ready_timeout_seconds": 60.0, "device_mib": 1000,
              **launch}
    return order, WorkerLaunch(argv=argv, **fields)


async def test_the_agent_keeps_the_protocol(coordinator, tmp_path):
    coordinator = await coordinator()
    tree = _agent(tmp_path, coordinator.url, coordinator.secret)
    try:
        directory, recorder = coordinator.directory, coordinator.recorder
        await until(lambda: directory.session(AGENT_ID) is not None, timeout=START)
        session = directory.session(AGENT_ID)

        # Its registration carries a snapshot that reads: its devices, eligibility coded.
        [slice_report] = session.registration.snapshot.slices
        devices = {d.device.id: d.eligibility for d in slice_report.devices}
        assert slice_report.name == "nvidia" and set(devices) == {"nvidia:0", "nvidia:1"}
        assert devices["nvidia:0"].eligible and not devices["nvidia:1"].eligible

        # It reports every heartbeat (within half of one either way), renewing its lease.
        await asyncio.sleep(2.0)
        times = recorder.report_times()[-8:]
        gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
        assert HEARTBEAT * 0.5 <= statistics.median(gaps) <= HEARTBEAT * 1.5, gaps
        assert not session.lost

        # A place: SPAWNED with its pid before READY, its engine on the ordered port.
        port = free_port()
        run = session.start(*_engine(port))
        await asyncio.wait_for(run.ready(), START)
        assert run.pid > 0
        assert [e for e in recorder.events() if e[1] == "m#1"][:2] == [
            ("EVENT_KIND_SPAWNED", "m#1", 1), ("EVENT_KIND_READY", "m#1", 1)]
        assert not LoopbackPort(port).is_free()

        # The same command delivered again, and the same generation under a new id: done once.
        recorder.again = [recorder.delivered[0]]
        session.send(place=PlaceCommand(*_engine(port)))
        await asyncio.sleep(1.0)
        assert recorder.again == [], "delivered again"
        assert [e for e in recorder.events() if e[0] == "EVENT_KIND_SPAWNED"] == [
            ("EVENT_KIND_SPAWNED", "m#1", 1)]

        # Its own look before a start: another user's GPU, or one short of the launch's memory.
        refused = session.start(*_engine(free_port(), "r#2", device=FOREIGN))
        with pytest.raises(DevicesInUse):
            await asyncio.wait_for(refused.ready(), START)
        order, launch = _engine(free_port(), "r#3")
        short = session.start(order, dataclasses.replace(launch, device_mib=99000))
        with pytest.raises(InsufficientMemory):
            await asyncio.wait_for(short.ready(), START)
        bad = session.start(*_engine(free_port(), "r#4", health_path=""))
        with pytest.raises(ReplicaStartFailed):
            await asyncio.wait_for(bad.ready(), START)
        assert run.poll() is None, "a refusal touches nothing that runs"

        # An unload: STOPPED once nothing of it is left.
        run.terminate()
        assert await run.exited(within=START) and run.poll() == 0
        assert LoopbackPort(port).is_free()

        # Told to register again (its session lost), it does: a new epoch.
        directory.lose(AGENT_ID, "test")
        await until(lambda: not directory.session(AGENT_ID).lost, timeout=START)
        session = directory.session(AGENT_ID)
        assert session.epoch > 1

        # Stopped (SIGTERM; CTRL_BREAK on Windows): its engines unloaded, exit 0. A Windows
        # parent with no console cannot send the break: it ends the agent's job, and the
        # engines' jobs, nested in it, end with it.
        port = free_port()
        await asyncio.wait_for(session.start(*_engine(port, generation=2)).ready(), START)
        tree.terminate()
        code = await _exits(tree, START)
        if _can_ask_to_stop():
            assert code == 0
        await until(lambda: LoopbackPort(port).is_free(), timeout=10)
    finally:
        tree.kill()


async def test_a_wrong_secret_is_exit_2(coordinator, tmp_path):
    coordinator = await coordinator()
    assert await _exits(_agent(tmp_path, coordinator.url, "wrong"), START) == 2


async def test_an_unknown_protocol_version_is_exit_2(coordinator, tmp_path):
    coordinator = await coordinator()
    tree = _agent(tmp_path, coordinator.url + "/v0", coordinator.secret)
    assert await _exits(tree, START) == 2


async def test_with_its_coordinator_gone_for_three_leases_it_unloads_and_exits_0(coordinator,
                                                                               tmp_path):
    coordinator = await coordinator()
    tree = _agent(tmp_path, coordinator.url, coordinator.secret)
    try:
        await until(lambda: coordinator.directory.session(AGENT_ID) is not None, timeout=START)
        port = free_port()
        run = coordinator.directory.session(AGENT_ID).start(*_engine(port))
        await asyncio.wait_for(run.ready(), START)
        await coordinator.stop_listening()
        began = time.monotonic()
        assert await _exits(tree, 3 * LEASE + 30) == 0
        assert time.monotonic() - began >= 3 * LEASE * 0.9
        assert LoopbackPort(port).is_free()
    finally:
        tree.kill()


@pytest.mark.skipif(not _can_ask_to_stop(), reason="no console to send CTRL_BREAK through")
async def test_told_to_stop_with_a_drain_it_drains_then_exits_0(coordinator, tmp_path):
    """1.0 (PROCESS.md, Drain): its snapshots say ``draining``, a place is refused, and it
    exits 0 once its last replica is unloaded; its engine runs until then."""
    coordinator = await coordinator()
    tree = _agent(tmp_path, coordinator.url, coordinator.secret, (CARD, FOREIGN),
                  "--drain-seconds", "60")
    try:
        directory = coordinator.directory
        await until(lambda: directory.session(AGENT_ID) is not None, timeout=START)
        session = directory.session(AGENT_ID)
        port = free_port()
        run = session.start(*_engine(port))
        await asyncio.wait_for(run.ready(), START)
        tree.terminate()
        await until(lambda: session.draining, timeout=START)
        refused = session.start(*_engine(free_port(), "r#2"))
        with pytest.raises(ReplicaStartFailed):
            await asyncio.wait_for(refused.ready(), START)
        assert tree.poll() is None and not LoopbackPort(port).is_free()
        run.terminate()
        assert await _exits(tree, START) == 0
        assert LoopbackPort(port).is_free()
    finally:
        tree.kill()
