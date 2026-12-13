"""``AdmissionChannel``: a gateway worker's stream to its supervisor (D30), against a fake
supervisor on a real loopback stream: hello, calls answered out of order, cancels, the end of
the stream, pings, metrics pulls, drain, and every refusal raised in the supervisor's words."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Optional

import pytest

from omnia_infer.core.envelope import Envelope
from omnia_infer.core.telemetry.merge import MetricFamilies, MetricFamily
from omnia_infer.devices import DevicesInUse
from omnia_infer.inference.engines.launch import InsufficientMemory
from omnia_infer.inference.serving.gateway.channel import (
    AdmissionChannel,
    ChannelLost,
    NotRegistered,
    RemoteFailure,
    SupervisorFailure,
)
from omnia_infer.inference.serving.gateway.messages import (
    Admit,
    Admitted,
    Bye,
    Cancel,
    Drain,
    Ensure,
    Ensured,
    Failure,
    Frame,
    Hello,
    MetricsPull,
    MetricsSnapshot,
    Outcome,
    Ping,
    Pong,
    Ready,
    RefusalReason,
    Refused,
    Release,
    Resolve,
    Resolved,
    StreamEnded,
    Welcome,
)
from omnia_infer.inference.serving.replicas.request_queue import (
    Displaced,
    LoadTimeout,
    QueueFull,
)
from omnia_infer.inference.serving.routing.saturation import Saturated
from omnia_infer.inference.serving.routing.table.source import EnsureRefused

WELCOME = Welcome(5, False, "", "http://control", "http://admin")


class FakeSupervisor:
    """A supervisor's end: welcomes (or refuses) the hello, records every frame, and answers
    each through ``answer(message) -> reply or None``."""

    def __init__(self, answer: Callable[[Any], Optional[Any]] = lambda m: None, *,
                 welcome: bool = True) -> None:
        self.answer = answer
        self.welcome = welcome
        self.seen: list[Any] = []
        self.writer: Optional[asyncio.StreamWriter] = None
        self.server: Optional[asyncio.Server] = None

    async def start(self) -> str:
        self.server = await asyncio.start_server(self._connection, "127.0.0.1", 0)
        return f"127.0.0.1:{self.server.sockets[0].getsockname()[1]}"

    def send(self, message: Any) -> None:
        Envelope.write(self.writer, Frame.of(message).dumps())

    async def _connection(self, reader, writer) -> None:
        self.writer = writer
        hello = Frame.loads(await Envelope.read(reader)).body
        self.seen.append(hello)
        if not self.welcome:
            writer.close()
            return
        self.send(WELCOME)
        while (payload := await Envelope.read(reader)) is not None:
            message = Frame.loads(payload).body
            self.seen.append(message)
            reply = self.answer(message)
            if reply is not None:
                self.send(reply)

    async def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
        self.server.close()


async def _until(done) -> None:
    deadline = time.monotonic() + 10
    while not done():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.01)


async def _connected(supervisor: FakeSupervisor) -> AdmissionChannel:
    channel, welcome = await AdmissionChannel.connect(await supervisor.start(), worker_id="gw-3",
                                                      secret="s", version="0.18.0")
    assert welcome == WELCOME
    return channel


async def test_hello_says_who_it_is_and_the_welcome_is_returned():
    supervisor = FakeSupervisor()
    channel = await _connected(supervisor)
    [hello] = supervisor.seen
    assert isinstance(hello, Hello) and (hello.worker_id, hello.protocol, hello.secret,
                                         hello.version) == ("gw-3", 1, "s", "0.18.0")
    assert hello.pid > 0
    await channel.aclose()
    await supervisor.close()


async def test_a_refused_hello_is_a_permission_error():
    supervisor = FakeSupervisor(welcome=False)
    with pytest.raises(PermissionError):
        await AdmissionChannel.connect(await supervisor.start(), worker_id="gw-0", secret="x",
                                       version="0.18.0")
    await supervisor.close()


async def test_calls_are_answered_by_their_ids_in_any_order():
    held: list[Admit] = []

    def answer(message):
        if isinstance(message, Admit):
            held.append(message)
        if isinstance(message, Resolve):
            return Resolved(message.call, message.model, "gpu")
        return None

    supervisor = FakeSupervisor(answer)
    channel = await _connected(supervisor)
    first = asyncio.ensure_future(channel.admit(Admit(model="a", mode="gpu")))
    second = asyncio.ensure_future(channel.admit(Admit(model="b", mode="gpu")))
    await _until(lambda: len(held) == 2)
    assert held[0].call != held[1].call
    assert await channel.resolve("text", "m", "") == Resolved(3, "m", "gpu")
    supervisor.send(Admitted(held[1].call, 22, "b#1/1"))
    supervisor.send(Admitted(held[0].call, 21, "a#1/1"))
    assert (await first).ticket == 21 and (await second).ticket == 22
    await channel.aclose()
    await supervisor.close()


async def test_a_cancelled_admit_is_cancelled_at_the_supervisor_and_a_late_grant_released():
    supervisor = FakeSupervisor()
    channel = await _connected(supervisor)
    waiting = asyncio.ensure_future(channel.admit(Admit(model="a", mode="gpu")))
    await _until(lambda: any(isinstance(m, Admit) for m in supervisor.seen))
    waiting.cancel()
    await _until(lambda: any(isinstance(m, Cancel) for m in supervisor.seen))
    call = next(m for m in supervisor.seen if isinstance(m, Admit)).call
    supervisor.send(Admitted(call, 9, "a#1/1"))  # granted just as it gave up
    await _until(lambda: Release(9, Outcome.UNSENT) in supervisor.seen)
    await channel.aclose()
    await supervisor.close()


async def test_the_streams_end_fails_every_call_waiting():
    supervisor = FakeSupervisor()
    channel = await _connected(supervisor)
    waiting = asyncio.ensure_future(channel.ensure("m", "gpu"))
    await _until(lambda: any(isinstance(m, Ensure) for m in supervisor.seen))
    supervisor.writer.close()
    with pytest.raises(ChannelLost):
        await waiting
    await asyncio.wait_for(channel.closed(), 10)
    assert channel.is_closed
    with pytest.raises(ChannelLost):
        await channel.resolve("text", "m", "")
    channel.release(1, Outcome.DONE)  # dropped: the supervisor released everything already
    await channel.aclose()
    await supervisor.close()


async def test_pings_metrics_pulls_drain_and_the_one_way_messages():
    supervisor = FakeSupervisor()
    channel = await _connected(supervisor)
    family = MetricFamily("x_total", "x", "counter")
    channel.on_metrics(lambda: MetricFamilies((family,)))
    drained = []
    channel.on_drain(lambda: drained.append(True))
    supervisor.send(Ping(7))
    supervisor.send(MetricsPull(4))
    supervisor.send(Drain())
    channel.ready()
    channel.release(3, Outcome.STREAMING)
    channel.stream_ended(3)
    channel.bye(0)
    await _until(lambda: Bye(0) in supervisor.seen and drained)
    assert Pong(7) in supervisor.seen and MetricsSnapshot(4, (family,)) in supervisor.seen
    # 1.0: its last words are its metrics as it ends (unasked, call 0), then Bye
    assert supervisor.seen.index(MetricsSnapshot(0, (family,))) < supervisor.seen.index(Bye(0))
    assert [m for m in supervisor.seen if isinstance(m, (Ready, Release, StreamEnded))] == [
        Ready(), Release(3, Outcome.STREAMING), StreamEnded(3)]
    await channel.aclose()
    await supervisor.close()


@pytest.mark.parametrize("reason, raised", [
    (RefusalReason.QUEUE_FULL, QueueFull), (RefusalReason.DISPLACED, Displaced),
    (RefusalReason.LOAD_TIMEOUT, LoadTimeout), (RefusalReason.SATURATED, Saturated),
    (RefusalReason.ENGINE_BUSY, EnsureRefused),
    (RefusalReason.INSUFFICIENT_MEMORY, InsufficientMemory),
    (RefusalReason.IN_USE_BY_ANOTHER_USER, DevicesInUse),
    (RefusalReason.NOT_REGISTERED, NotRegistered), (RefusalReason.UNAVAILABLE, ChannelLost),
])
async def test_a_refusal_is_raised_as_the_serving_layers_own_in_its_words(reason, raised):
    supervisor = FakeSupervisor(lambda m: Refused(m.call, reason, "the words", 7)
                                if isinstance(m, Admit) else None)
    channel = await _connected(supervisor)
    with pytest.raises(raised) as caught:
        await channel.admit(Admit(model="m", mode="gpu"))
    if raised is not ChannelLost:
        assert caught.value.args[0] == "the words"
    if raised is Saturated:
        assert caught.value.retry_after == 7
    await channel.aclose()
    await supervisor.close()


def test_a_remote_failure_is_raised_as_the_supervisor_raised_it():
    with pytest.raises(RemoteFailure) as caught:
        RemoteFailure.check(Failure("queue_full", "full", 429, (), 5))
    failure = caught.value
    assert (failure.code, failure.status, failure.message, failure.retry_after) == (
        "queue_full", 429, "full", 5)
    with pytest.raises(SupervisorFailure, match="a bug"):
        RemoteFailure.check(Failure("", "a bug", 500))
    RemoteFailure.check(None)
    assert Ensured(1).error is None


async def test_metrics_too_large_for_a_frame_go_unanswered_and_the_stream_lives_on(monkeypatch):
    """Review: an oversized snapshot (many tenants) must not read as a broken stream: the pull
    goes unanswered (the supervisor counts a miss) and calls keep working."""
    supervisor = FakeSupervisor(lambda m: Resolved(m.call, m.model, "gpu")
                                if isinstance(m, Resolve) else None)
    channel = await _connected(supervisor)
    monkeypatch.setattr(Envelope, "MAX_BYTES", 2000)
    channel.on_metrics(lambda: MetricFamilies(tuple(
        MetricFamily(f"x{i}_total", "x" * 200, "counter") for i in range(20))))
    supervisor.send(MetricsPull(9))
    supervisor.send(Ping(3))
    await _until(lambda: Pong(3) in supervisor.seen)
    assert not channel.is_closed
    assert not any(isinstance(m, MetricsSnapshot) for m in supervisor.seen)
    assert (await channel.resolve("text", "m", "")).model == "m"
    await channel.aclose()
    await supervisor.close()


async def test_a_drain_said_before_its_callback_is_registered_is_not_lost():
    """Review: a ``Drain`` while the worker still waits for its first route table reaches the
    callback registered after it."""
    supervisor = FakeSupervisor()
    channel = await _connected(supervisor)
    supervisor.send(Drain())
    supervisor.send(Ping(5))
    await _until(lambda: Pong(5) in supervisor.seen)
    drained = []
    channel.on_drain(lambda: drained.append(True))
    assert drained == [True]
    await channel.aclose()
    await supervisor.close()
