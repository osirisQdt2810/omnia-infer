"""ZMTP 3.0 on asyncio streams: our SUB listening for a PUB, our PUB dialling a SUB, against a
peer written here byte by byte, and against libzmq itself where ``pyzmq`` is installed (the
vLLM environment)."""

from __future__ import annotations

import asyncio
import contextlib

import pytest

from omnia_infer.inference.engines.kv import ZmtpError, ZmtpPublisher, ZmtpSubscriber
from omnia_infer.inference.engines.kv.zmtp import _GREETING, _Peer

pytestmark = pytest.mark.timeout(30)


async def _pair(topic: bytes = b"") -> tuple[ZmtpSubscriber, ZmtpPublisher]:
    subscriber = await ZmtpSubscriber.listen("127.0.0.1", 0, topic)
    publisher = ZmtpPublisher("127.0.0.1", subscriber.port)
    publisher.start()
    await asyncio.wait_for(publisher.subscribed(), 5)
    return subscriber, publisher


async def test_a_multipart_message_reaches_the_subscriber():
    subscriber, publisher = await _pair()
    try:
        assert await publisher.publish([b"", (7).to_bytes(8, "big"), b"payload"])
        assert await asyncio.wait_for(subscriber.receive(), 5) == [
            b"", (7).to_bytes(8, "big"), b"payload"]
    finally:
        await publisher.aclose()
        await subscriber.aclose()


async def test_long_frames_cross_whole():
    subscriber, publisher = await _pair()
    try:
        big = bytes(range(256)) * 4096  # 1 MiB: an 8-byte length
        # Read while it is written: 1 MiB is more than a socket's buffers may hold, so a
        # publish awaited before anyone reads can wait on its drain for good (seen on macOS).
        received = asyncio.ensure_future(subscriber.receive())
        await asyncio.wait_for(publisher.publish([b"t", b"\x00" * 8, big]), 10)
        assert (await asyncio.wait_for(received, 10))[2] == big
    finally:
        await publisher.aclose()
        await subscriber.aclose()


async def test_only_a_matching_topic_goes_out():
    subscriber, publisher = await _pair(b"kv")
    try:
        assert not await publisher.publish([b"other", b"x"])
        assert await publisher.publish([b"kv-events", b"y"])
        assert await asyncio.wait_for(subscriber.receive(), 5) == [b"kv-events", b"y"]
    finally:
        await publisher.aclose()
        await subscriber.aclose()


async def test_before_a_subscriber_a_message_is_dropped():
    publisher = ZmtpPublisher("127.0.0.1", 9)  # nothing listens: it keeps dialling
    publisher.start()
    try:
        assert not await publisher.publish([b"", b"x"]) and not publisher.connected
    finally:
        await publisher.aclose()


async def test_a_publisher_that_goes_away_is_said_once_and_the_next_one_is_heard():
    subscriber, publisher = await _pair()
    try:
        await publisher.aclose()
        with pytest.raises(ZmtpError):
            await asyncio.wait_for(subscriber.receive(), 5)
        again = ZmtpPublisher("127.0.0.1", subscriber.port)
        again.start()
        await asyncio.wait_for(again.subscribed(), 5)
        await again.publish([b"", b"second"])
        assert await asyncio.wait_for(subscriber.receive(), 5) == [b"", b"second"]
        assert subscriber.connections == 2
        await again.aclose()
    finally:
        await subscriber.aclose()


async def _raw_peer(port: int, greeting: bytes = _GREETING,
                    socket_type: bytes = b"PUB") -> tuple[asyncio.StreamReader,
                                                          asyncio.StreamWriter]:
    """A peer written here: greets with ``greeting`` and says READY as ``socket_type``."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(greeting)
    await reader.readexactly(64)
    body = _Peer.command(b"READY", {b"Socket-Type": socket_type})
    writer.write(bytes([0x04, len(body)]) + body)
    await writer.drain()
    return reader, writer


async def test_the_handshake_says_ready_as_sub_and_subscribes_as_a_message():
    subscriber = await ZmtpSubscriber.listen("127.0.0.1", 0, b"t")
    try:
        reader, writer = await _raw_peer(subscriber.port)
        flags, size = await reader.readexactly(2)
        name, properties = _Peer.parse_command(await reader.readexactly(size))
        assert flags == 0x04 and name == b"READY"
        assert properties == {b"Socket-Type": b"SUB"}
        assert await reader.readexactly(4) == b"\x00\x02\x01t"  # 3.0: subscribe as a message
        writer.close()
    finally:
        await subscriber.aclose()


async def test_a_ping_is_answered_with_its_context_and_the_message_still_arrives():
    subscriber = await ZmtpSubscriber.listen("127.0.0.1", 0)
    try:
        reader, writer = await _raw_peer(subscriber.port)
        await reader.readexactly(2 + 25 + 3)  # READY, then the subscription
        receiving = asyncio.ensure_future(subscriber.receive())
        ping = b"\x04PING" + b"\x00\x0a" + b"ctx"
        writer.write(bytes([0x04, len(ping)]) + ping + b"\x01\x01a" + b"\x00\x01b")
        await writer.drain()
        assert await asyncio.wait_for(receiving, 5) == [b"a", b"b"]
        flags, size = await reader.readexactly(2)
        assert flags == 0x04 and await reader.readexactly(size) == b"\x04PONGctx"
        writer.close()
    finally:
        await subscriber.aclose()


@pytest.mark.parametrize("greeting, socket_type", [
    (_GREETING[:12] + b"CURVE".ljust(20, b"\x00") + _GREETING[32:], b"PUB"),
    (_GREETING, b"REQ"),
    (b"\x00" * 64, b"PUB"),
], ids=["curve", "req", "not_zmtp"])
async def test_a_peer_it_may_not_talk_to_is_turned_away(greeting, socket_type):
    subscriber = await ZmtpSubscriber.listen("127.0.0.1", 0)
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", subscriber.port)
        with contextlib.suppress(ConnectionError, asyncio.IncompleteReadError):
            writer.write(greeting)
            await reader.readexactly(64)
            body = _Peer.command(b"READY", {b"Socket-Type": socket_type})
            writer.write(bytes([0x04, len(body)]) + body)
            await writer.drain()
            await asyncio.wait_for(reader.read(), 5)  # until it closes the connection
        assert subscriber.connections == 0
        writer.close()
    finally:
        await subscriber.aclose()


def test_a_malformed_command_is_refused():
    with pytest.raises(ZmtpError):
        _Peer.parse_command(b"\x05REA")
    with pytest.raises(ZmtpError):
        _Peer.parse_command(b"\x05READY\x0bSocket-Type\x00\x00\x00\x09PUB")


async def test_a_frame_over_its_bound_breaks_the_connection(monkeypatch):
    monkeypatch.setattr(_Peer, "MAX_FRAME", 40)  # READY (25 bytes) passes
    subscriber, publisher = await _pair()
    try:
        await publisher.publish([b"", b"x" * 64])
        with pytest.raises(ZmtpError):
            await asyncio.wait_for(subscriber.receive(), 5)
    finally:
        await publisher.aclose()
        await subscriber.aclose()


async def test_libzmq_pub_dials_our_sub():
    """vLLM's own publisher, as it runs on a plain loopback endpoint: it connects."""
    zmq = pytest.importorskip("zmq")
    zmq_asyncio = pytest.importorskip("zmq.asyncio")

    subscriber = await ZmtpSubscriber.listen("127.0.0.1", 0)
    context = zmq_asyncio.Context()
    pub = context.socket(zmq.PUB)
    pub.connect(f"tcp://127.0.0.1:{subscriber.port}")
    try:
        for _ in range(100):  # until its subscription has arrived
            await pub.send_multipart([b"", (1).to_bytes(8, "big"), b"hello"])
            try:
                frames = await asyncio.wait_for(subscriber.receive(), 0.1)
                break
            except asyncio.TimeoutError:
                continue
        assert frames == [b"", (1).to_bytes(8, "big"), b"hello"]
    finally:
        pub.close(linger=0)
        context.term()
        await subscriber.aclose()


async def test_our_pub_dials_a_libzmq_sub():
    zmq = pytest.importorskip("zmq")
    zmq_asyncio = pytest.importorskip("zmq.asyncio")

    context = zmq_asyncio.Context()
    sub = context.socket(zmq.SUB)
    port = sub.bind_to_random_port("tcp://127.0.0.1")
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    publisher = ZmtpPublisher("127.0.0.1", port)
    publisher.start()
    receiving = asyncio.ensure_future(sub.recv_multipart())  # libzmq acts only when used
    try:
        await asyncio.wait_for(publisher.subscribed(), 5)
        await publisher.publish([b"", b"x" * 300, b"end"])
        assert await asyncio.wait_for(receiving, 5) == [b"", b"x" * 300, b"end"]
    finally:
        await publisher.aclose()
        sub.close(linger=0)
        context.term()


async def test_while_a_publisher_is_connected_another_is_turned_away():
    subscriber, publisher = await _pair()
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", subscriber.port)
        assert await asyncio.wait_for(reader.read(), 5) == b""  # closed at once
        writer.close()
        await publisher.publish([b"", b"still the first"])
        assert await asyncio.wait_for(subscriber.receive(), 5) == [b"", b"still the first"]
        assert subscriber.connections == 1
    finally:
        await publisher.aclose()
        await subscriber.aclose()


async def test_a_message_of_too_many_frames_or_unread_pongs_breaks_the_connection(monkeypatch):
    monkeypatch.setattr(_Peer, "MAX_FRAMES", 3)
    subscriber, publisher = await _pair()
    try:
        await publisher.publish([b""] * 5)
        with pytest.raises(ZmtpError):
            await asyncio.wait_for(subscriber.receive(), 5)
    finally:
        await publisher.aclose()
        await subscriber.aclose()
    monkeypatch.setattr(_Peer, "MAX_UNREAD", 0)
    subscriber = await ZmtpSubscriber.listen("127.0.0.1", 0)
    try:
        reader, writer = await _raw_peer(subscriber.port)
        writer.transport.pause_reading()
        receiving = asyncio.ensure_future(subscriber.receive())
        ping = b"\x04PING" + b"\x00\x0a" + b"c" * 16
        frame = bytes([0x04, len(ping)]) + ping
        for _ in range(400):  # until its own buffers are full and the PONGs pile up
            if receiving.done():
                break
            writer.write(frame * 1000)
            await asyncio.sleep(0)
        with pytest.raises(ZmtpError):
            await asyncio.wait_for(receiving, 10)
        writer.close()
    finally:
        await subscriber.aclose()


def test_a_ready_with_many_properties_parses_in_one_pass():
    body = _Peer.command(b"READY", {bytes([i]): b"v" for i in range(200)})
    name, properties = _Peer.parse_command(body)
    assert name == b"READY" and len(properties) == 200
