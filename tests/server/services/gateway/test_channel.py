"""``GatewayChannel``: the supervisor's end of the gateway channel (D30), driven here by raw
frames on a real loopback stream: who it takes, what it answers, and what it does once a
worker is gone."""

from __future__ import annotations

import asyncio
import time
from typing import Optional

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.envelope import Envelope
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.core.telemetry.merge import Label, MetricFamily, MetricSample
from omnia_infer.inference.serving.gateway.messages import (
    Admit,
    Admitted,
    Bye,
    Cancel,
    Drain,
    Ensure,
    Ensured,
    Frame,
    Hello,
    MetricsPull,
    MetricsSnapshot,
    Outcome,
    Ping,
    Pong,
    Ready,
    Release,
    Resolve,
    Resolved,
    StreamEnded,
    Welcome,
)
from omnia_infer.server.services.failures import ModelNotOffered, UnknownModel
from omnia_infer.server.services.gateway.channel import GatewayChannel
from omnia_infer.server.services.metrics import GatewayProcessMetrics

SECRET = "run-secret"
VERSION = "0.18.0"


class FakeBroker:
    def __init__(self) -> None:
        self.seen: list[tuple] = []
        self.gate = asyncio.Event()
        self.gate.set()

    async def admit(self, worker_id, admit):
        self.seen.append(("admit", worker_id, admit.call))
        await self.gate.wait()
        return Admitted(admit.call, 7, "m#1/1", "http://127.0.0.1:9")

    def release(self, worker_id, ticket, outcome):
        self.seen.append(("release", worker_id, ticket, outcome))

    def stream_ended(self, worker_id, ticket):
        self.seen.append(("stream_ended", worker_id, ticket))

    def cancel(self, worker_id, call):
        self.seen.append(("cancel", worker_id, call))

    def forget(self, worker_id):
        self.seen.append(("forget", worker_id))
        return 0


class FakeResolver:
    def named(self, kind, model_id, mode):
        if model_id == "nope":
            raise UnknownModel(f"{model_id!r} is not a model this server has ever heard of",
                               model=model_id)
        if model_id == "boom":
            raise RuntimeError("a bug")
        return ModelRef(model_id, mode or Mode.GPU)

    async def ensure(self, ref):
        if ref.id == "filtered":
            raise ModelNotOffered("'filtered' is not offered on this server for gpu",
                                  model=ref.id, mode="gpu", filter="qwen*")


class Worker:
    """A worker's end of the stream, frame by frame."""

    def __init__(self, reader, writer) -> None:
        self.reader, self.writer = reader, writer

    @classmethod
    async def connect(cls, port: int, *, secret=SECRET, version=VERSION, protocol=1,
                      worker_id="gw-0") -> "Worker":
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        worker = cls(reader, writer)
        worker.send(Hello(worker_id, 4242, version, protocol, secret))
        return worker

    def send(self, message) -> None:
        Envelope.write(self.writer, Frame.of(message).dumps())

    async def read(self, timeout: float = 10.0) -> Optional[object]:
        payload = await asyncio.wait_for(Envelope.read(self.reader), timeout)
        return None if payload is None else Frame.loads(payload).body

    async def next(self, kind: type, timeout: float = 10.0):
        """The next message of ``kind``, skipping pings."""
        while True:
            message = await self.read(timeout)
            if message is None or isinstance(message, kind):
                return message

    def close(self) -> None:
        self.writer.close()


@pytest.fixture
async def channel():
    broker, forgotten, registry = FakeBroker(), [], MetricRegistry()
    channel = GatewayChannel(broker, FakeResolver(), SECRET, version=VERSION,
                             welcome=lambda pid: Welcome(9, True, "", "http://c", "http://a",
                                                         f"share-{pid}"),
                             on_forget=forgotten.append,
                             metrics=GatewayProcessMetrics(registry, "supervisor",
                                                           supervisor=True))
    channel.broker, channel.forgotten, channel.registry = broker, forgotten, registry
    channel.port = await channel.start()
    yield channel
    await channel.stop()


async def _until(done) -> None:
    deadline = time.monotonic() + 10
    while not done():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.01)


async def test_a_worker_with_the_secret_is_welcomed(channel):
    worker = await Worker.connect(channel.port)
    assert await worker.read() == Welcome(9, True, "", "http://c", "http://a", "share-4242")
    assert "gw-0" in channel.connected() and channel.ready() == set()
    worker.send(Ready())
    await _until(lambda: channel.ready() == {"gw-0"})
    worker.close()


@pytest.mark.parametrize("hello", [{"secret": "wrong"}, {"version": "0.17.0"}, {"protocol": 2}],
                         ids=["secret", "version", "protocol"])
async def test_a_wrong_hello_is_refused_by_closing_the_stream(channel, hello):
    worker = await Worker.connect(channel.port, **hello)
    assert await worker.read() is None
    assert channel.connected() == {}


async def test_a_stream_not_opening_with_hello_is_closed(channel):
    reader, writer = await asyncio.open_connection("127.0.0.1", channel.port)
    Envelope.write(writer, Frame.of(Ready()).dumps())
    assert await asyncio.wait_for(Envelope.read(reader), 10) is None
    writer.close()


async def test_each_frame_reaches_the_broker_and_an_admit_is_answered(channel):
    worker = await Worker.connect(channel.port)
    await worker.read()
    worker.send(Admit(3, "m", "gpu"))
    assert await worker.next(Admitted) == Admitted(3, 7, "m#1/1", "http://127.0.0.1:9")
    worker.send(Release(7, Outcome.STREAMING))
    worker.send(StreamEnded(7))
    worker.send(Cancel(4))
    await _until(lambda: len(channel.broker.seen) == 4)
    assert channel.broker.seen == [("admit", "gw-0", 3),
                                   ("release", "gw-0", 7, Outcome.STREAMING),
                                   ("stream_ended", "gw-0", 7), ("cancel", "gw-0", 4)]
    worker.close()


async def test_resolve_and_ensure_are_answered_with_the_resolvers_refusals(channel):
    worker = await Worker.connect(channel.port)
    await worker.read()
    worker.send(Resolve(1, "text", "m", "cpu"))
    assert await worker.next(Resolved) == Resolved(1, "m", "cpu")
    worker.send(Resolve(2, "text", "nope", ""))
    refused = await worker.next(Resolved)
    assert (refused.error.code, refused.error.status) == ("unknown_model", 400)
    assert refused.error.extra == (Label("model", "nope"),)
    worker.send(Resolve(3, "text", "boom", ""))
    assert (await worker.next(Resolved)).error.code == ""  # a failure no code names: 500
    worker.send(Ensure(4, "m", "gpu"))
    assert await worker.next(Ensured) == Ensured(4)
    worker.send(Ensure(5, "filtered", "gpu"))
    failure = (await worker.next(Ensured)).error
    assert [label.name for label in failure.extra] == ["model", "mode", "filter"]
    assert failure.retry_after is None
    worker.close()


async def test_a_worker_is_forgotten_once_its_stream_ends(channel):
    worker = await Worker.connect(channel.port)
    await worker.read()
    worker.close()
    await _until(lambda: channel.forgotten == ["gw-0"])
    assert ("forget", "gw-0") in channel.broker.seen and channel.connected() == {}


async def test_a_broken_frame_ends_the_stream(channel):
    worker = await Worker.connect(channel.port)
    await worker.read()
    worker.writer.write(b"\x01\x00\x00\x00\x00")
    assert await worker.next(type(None)) is None
    await _until(lambda: channel.forgotten == ["gw-0"])


async def test_a_second_stream_of_the_same_worker_replaces_the_first(channel):
    first = await Worker.connect(channel.port)
    await first.read()
    second = await Worker.connect(channel.port)
    await second.read()
    assert await first.next(type(None)) is None
    assert channel.forgotten == ["gw-0"] and "gw-0" in channel.connected()
    second.close()


async def test_pings_are_answered_and_the_last_pong_is_kept(channel, monkeypatch):
    monkeypatch.setattr(GatewayChannel, "ping_seconds", 0.01)
    worker = await Worker.connect(channel.port)
    await worker.read()
    before = channel.connected()["gw-0"]
    ping = await worker.next(Ping)
    worker.send(Pong(ping.seq))
    await _until(lambda: channel.connected()["gw-0"] > before)
    worker.close()


async def test_a_scrape_pulls_each_ready_workers_metrics_and_counts_a_miss(channel, monkeypatch):
    monkeypatch.setattr(GatewayChannel, "pull_seconds", 0.2)
    answering = await Worker.connect(channel.port, worker_id="gw-0")
    silent = await Worker.connect(channel.port, worker_id="gw-1")
    for worker in (answering, silent):
        await worker.read()
        worker.send(Ready())
    await _until(lambda: channel.ready() == {"gw-0", "gw-1"})
    family = MetricFamily("x_total", "x", "counter", (MetricSample("x_total", (), 1.0),))

    async def answer() -> None:
        pull = await answering.next(MetricsPull)
        answering.send(MetricsSnapshot(pull.call, (family,)))

    answered = asyncio.ensure_future(answer())
    families = await channel.families()
    await answered
    assert [f.families for f in families] == [(family,)]
    assert "omnia_infer_gateway_scrape_misses_total 1.0" in channel.registry.render()
    for worker in (answering, silent):
        worker.close()


async def test_a_scrape_with_no_ready_worker_pulls_nothing(channel):
    assert await channel.families() == []


async def test_a_worker_connecting_after_drain_is_told_to_drain_at_once(channel):
    """Found on Windows: a worker started again just before the shutdown connected after the
    drain and was never told, so the supervisor waited for it for good."""
    channel.drain_all()
    worker = await Worker.connect(channel.port)
    assert isinstance(await worker.read(), Welcome)
    assert await worker.next(Drain) == Drain()
    worker.close()


async def test_drain_is_told_to_every_worker_and_bye_is_heard(channel):
    worker = await Worker.connect(channel.port)
    await worker.read()
    channel.drain_all()
    assert await worker.next(Drain) == Drain()
    worker.send(Bye(0))
    worker.close()
    await _until(lambda: channel.forgotten == ["gw-0"])


async def test_a_worker_is_settled_once_it_said_bye_or_holds_no_stream(channel):
    """The fleet forgets a retired worker only once nothing more can come from it."""
    assert channel.settled("gw-0")  # none held
    worker = await Worker.connect(channel.port)
    await worker.read()
    assert not channel.settled("gw-0")
    worker.send(Bye(0))
    await _until(lambda: channel.settled("gw-0"))
    worker.close()


async def test_one_worker_is_told_to_drain_alone(channel):
    """A recycle drains the worker it replaced, and no other."""
    kept = await Worker.connect(channel.port, worker_id="gw-0")
    replaced = await Worker.connect(channel.port, worker_id="gw-1")
    for worker in (kept, replaced):
        await worker.read()
    channel.drain("gw-1")
    channel.drain("gw-1")  # told once
    channel.drain("gw-9")  # not connected: nothing
    assert await replaced.next(Drain) == Drain()
    kept.send(Ready())
    await _until(lambda: channel.ready() == {"gw-0"})  # gw-0 was never told
    for worker in (kept, replaced):
        worker.close()


async def test_a_missed_pull_shows_the_last_answer_and_a_gone_workers_counters_stay(
        channel, monkeypatch):
    """A merged counter never goes down: a worker that misses a pull shows what it last
    answered, and once it is gone its counters (not its gauges) are kept."""
    monkeypatch.setattr(GatewayChannel, "pull_seconds", 0.2)
    worker = await Worker.connect(channel.port)
    await worker.read()
    worker.send(Ready())
    await _until(lambda: channel.ready() == {"gw-0"})
    counter = MetricFamily("x_total", "x", "counter", (MetricSample("x_total", (), 5.0),))
    gauge = MetricFamily("y", "y", "gauge", (MetricSample("y", (), 3.0),))

    async def answer() -> None:
        pull = await worker.next(MetricsPull)
        worker.send(MetricsSnapshot(pull.call, (counter, gauge)))

    answered = asyncio.ensure_future(answer())
    assert [f.families for f in await channel.families()] == [(counter, gauge)]
    await answered
    assert [f.families for f in await channel.families()] == [(counter, gauge)]  # missed
    worker.close()
    await _until(lambda: channel.forgotten == ["gw-0"])
    assert [f.families for f in await channel.families()] == [(counter,)]


async def test_a_workers_last_metrics_sent_before_bye_are_kept_once_it_is_gone(channel):
    """1.0: a worker sends its metrics unasked (call 0) just before ``Bye``: what it counted
    since the last scrape is kept in the sums once it is forgotten."""
    worker = await Worker.connect(channel.port)
    await worker.read()
    worker.send(Ready())
    await _until(lambda: channel.ready() == {"gw-0"})
    counter = MetricFamily("x_total", "x", "counter", (MetricSample("x_total", (), 9.0),))
    worker.send(MetricsSnapshot(0, (counter,)))
    worker.send(Bye(0))
    worker.close()
    await _until(lambda: channel.forgotten == ["gw-0"])
    assert [f.families for f in await channel.families()] == [(counter,)]


async def test_a_snapshot_is_kept_as_it_arrives_even_if_the_worker_goes_at_once(channel):
    """Review: what a worker answered is its last metrics from the moment it arrives, so a
    worker that goes right after answering keeps its newest counts."""
    worker = await Worker.connect(channel.port)
    await worker.read()
    worker.send(Ready())
    await _until(lambda: channel.ready() == {"gw-0"})
    counter = MetricFamily("x_total", "x", "counter", (MetricSample("x_total", (), 7.0),))
    worker.send(MetricsSnapshot(41, (counter,)))  # a pull's answer, the scrape not yet back
    worker.close()
    await _until(lambda: channel.forgotten == ["gw-0"])
    assert [f.families for f in await channel.families()] == [(counter,)]
