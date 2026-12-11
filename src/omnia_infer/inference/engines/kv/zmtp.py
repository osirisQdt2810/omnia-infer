"""ZMTP 3.0 (the ZeroMQ wire protocol, NULL mechanism) on asyncio streams: just enough to hear an
engine's PUB socket with no compiled package, on every OS, with no thread (C1).

The subscriber listens and the publisher dials, as vLLM's own publisher does on a plain loopback
address (it binds only a wildcard); libzmq speaks ZMTP 3.0 to a peer that greets with 3.0, so
a subscription travels as a message (``\\x01`` + topic) and a 3.1 ``SUBSCRIBE`` command is read
too.

Holds: ``ZmtpError`` (a peer that does not speak ZMTP 3 with NULL as the socket type wanted, or
a frame over its bound), ``ZmtpSubscriber`` (a SUB socket that listens for one publisher at a
time) and ``ZmtpPublisher`` (a PUB socket that dials one subscriber and dials again when cut
off: the fake engine's and the tests').
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Callable, ClassVar, Optional, Sequence

_LOG = logging.getLogger(__name__)
#: ``0xFF``, 8 bytes of padding, ``0x7F``: the signature; then version 3.0 and NULL.
_GREETING = (b"\xff" + b"\x00" * 8 + b"\x7f" + bytes([3, 0]) + b"NULL".ljust(20, b"\x00")
             + b"\x00" + b"\x00" * 31)
_MORE, _LONG, _COMMAND = 0x01, 0x02, 0x04


class ZmtpError(ConnectionError):
    """The peer is not one this socket may talk to, or broke the protocol."""


class _Peer:
    """One ZMTP connection after its handshake: frames in, frames out."""

    #: The largest frame read, and the largest message (its frames together).
    MAX_FRAME: ClassVar[int] = 16 << 20
    MAX_MESSAGE: ClassVar[int] = 64 << 20
    #: The most frames in one message (an engine sends three: topic, sequence, payload).
    MAX_FRAMES: ClassVar[int] = 16
    #: Bytes of replies (PONGs) the peer may leave unread before it is dropped.
    MAX_UNREAD: ClassVar[int] = 64 << 10

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer
        #: Told of every command but ``PING`` (answered here): its name and what follows it.
        self.on_command: Callable[[bytes, bytes], None] = lambda _name, _data: None

    @classmethod
    async def handshake(cls, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                        socket_type: bytes, peer_types: frozenset[bytes]) -> _Peer:
        """Greet, read the peer's greeting, then exchange ``READY``.

        Raises:
            ZmtpError: not ZMTP 3, a mechanism other than NULL, or a socket type outside
                ``peer_types``.
            asyncio.IncompleteReadError, ConnectionError: the peer went away.
        """
        writer.write(_GREETING)
        await writer.drain()
        greeting = await reader.readexactly(64)
        if greeting[0] != 0xFF or greeting[9] != 0x7F or greeting[10] < 3:
            raise ZmtpError("the peer does not speak ZMTP 3")
        mechanism = greeting[12:32].rstrip(b"\x00")
        if mechanism != b"NULL":
            raise ZmtpError(f"the peer offers the {mechanism.decode('ascii', 'replace')} "
                            "mechanism; only NULL is spoken here")
        peer = cls(reader, writer)
        peer.write_frame(_COMMAND, cls.command(b"READY", {b"Socket-Type": socket_type}))
        await writer.drain()
        flags, body = await peer.read_frame()
        name, properties = cls.parse_command(body) if flags & _COMMAND else (b"", {})
        if name != b"READY":
            raise ZmtpError("the peer did not answer READY")
        kind = properties.get(b"Socket-Type", b"")
        if kind.upper() not in peer_types:
            raise ZmtpError(f"the peer is a {kind.decode('ascii', 'replace')} socket, not "
                            f"{' or '.join(t.decode() for t in sorted(peer_types))}")
        return peer

    @staticmethod
    def command(name: bytes, properties: Optional[dict[bytes, bytes]] = None) -> bytes:
        body = bytes([len(name)]) + name
        for key, value in (properties or {}).items():
            body += bytes([len(key)]) + key + len(value).to_bytes(4, "big") + value
        return body

    @staticmethod
    def parse_command(body: bytes) -> tuple[bytes, dict[bytes, bytes]]:
        """A command's name, and its properties when it is ``READY``.

        Raises:
            ZmtpError: a malformed command.
        """
        if not body or len(body) < 1 + body[0]:
            raise ZmtpError("a malformed ZMTP command")
        name, at = body[1:1 + body[0]], 1 + body[0]
        properties: dict[bytes, bytes] = {}
        while name == b"READY" and at < len(body):  # an offset: linear in the frame
            size = body[at]
            if len(body) < at + 1 + size + 4:
                raise ZmtpError("a malformed READY property")
            key = body[at + 1:at + 1 + size]
            length = int.from_bytes(body[at + 1 + size:at + 5 + size], "big")
            if len(body) < at + 5 + size + length:
                raise ZmtpError("a malformed READY property")
            properties[key] = body[at + 5 + size:at + 5 + size + length]
            at += 5 + size + length
        return name, properties

    async def read_frame(self) -> tuple[int, bytes]:
        """One frame: its flags and its body.

        Raises:
            ZmtpError: a frame over :attr:`MAX_FRAME`.
            asyncio.IncompleteReadError, ConnectionError: the peer went away.
        """
        head = await self.reader.readexactly(2)
        flags = head[0]
        if flags & _LONG:
            size = int.from_bytes(bytes([head[1]]) + await self.reader.readexactly(7), "big")
        else:
            size = head[1]
        if size > self.MAX_FRAME:
            raise ZmtpError(f"a ZMTP frame of {size} bytes is over the bound")
        return flags, await self.reader.readexactly(size)

    def write_frame(self, flags: int, body: bytes) -> None:
        if len(body) > 255:
            self.writer.write(bytes([flags | _LONG]) + len(body).to_bytes(8, "big") + body)
        else:
            self.writer.write(bytes([flags, len(body)]) + body)

    def write_message(self, frames: Sequence[bytes]) -> None:
        for index, frame in enumerate(frames):
            self.write_frame(_MORE if index < len(frames) - 1 else 0, frame)

    async def read_message(self) -> list[bytes]:
        """The next message's frames; a ``PING`` is answered and any other command is passed
        to :attr:`on_command`.

        Raises:
            ZmtpError: a message over :attr:`MAX_MESSAGE`, or a frame over its bound.
            asyncio.IncompleteReadError, ConnectionError: the peer went away.
        """
        frames: list[bytes] = []
        held = 0
        while True:
            flags, body = await self.read_frame()
            if flags & _COMMAND:
                name, _properties = self.parse_command(body)
                if name == b"PING":  # its 2-byte TTL, then a context echoed in the PONG
                    self.write_frame(_COMMAND, self.command(b"PONG") + body[3 + body[0]:][:16])
                    if self.writer.transport.get_write_buffer_size() > self.MAX_UNREAD:
                        raise ZmtpError("the peer reads none of its PONGs")
                else:
                    self.on_command(name, body[1 + body[0]:])
                continue
            held += len(body)
            if held > self.MAX_MESSAGE:
                raise ZmtpError(f"a ZMTP message over {self.MAX_MESSAGE} bytes")
            if len(frames) >= self.MAX_FRAMES:
                raise ZmtpError(f"a ZMTP message of more than {self.MAX_FRAMES} frames")
            frames.append(body)
            if not flags & _MORE:
                return frames

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.writer.close()


class ZmtpSubscriber:
    """A SUB socket listening on one loopback address; one publisher at a time: while one is
    connected another is turned away, so a local process cannot take an engine's place once it
    has dialled (the engine dials as soon as it starts, before it is ready). :meth:`receive`
    raises once when its publisher goes away, then waits for the next."""

    #: How long a peer may take to greet and say READY.
    handshake_seconds: ClassVar[float] = 5.0

    def __init__(self, topic: bytes = b"") -> None:
        self.topic = topic
        self._server: Optional[asyncio.AbstractServer] = None
        self._peer: Optional[_Peer] = None
        self._arrived = asyncio.Event()
        self._closed = False
        #: Connections still in their handshake: closed with the subscriber.
        self._pending: set[asyncio.StreamWriter] = set()
        #: Publishers that connected and greeted, since it began listening.
        self.connections = 0

    @classmethod
    async def listen(cls, host: str, port: int, topic: bytes = b"") -> ZmtpSubscriber:
        """Listen on ``host``:``port`` (0: any free port; :attr:`port` says which).

        Raises:
            OSError: the address cannot be bound.
        """
        subscriber = cls(topic)
        subscriber._server = await asyncio.start_server(subscriber._accept, host, port)
        return subscriber

    @property
    def port(self) -> int:
        assert self._server is not None
        return self._server.sockets[0].getsockname()[1]

    async def _accept(self, reader: asyncio.StreamReader,
                      writer: asyncio.StreamWriter) -> None:
        if self._closed or self._peer is not None:
            writer.close()
            return
        self._pending.add(writer)
        try:
            peer = await asyncio.wait_for(
                _Peer.handshake(reader, writer, b"SUB", frozenset({b"PUB", b"XPUB"})),
                self.handshake_seconds)
            peer.write_message([b"\x01" + self.topic])
            await writer.drain()
        except (ZmtpError, OSError, asyncio.IncompleteReadError, asyncio.TimeoutError) as exc:
            _LOG.info("a KV event publisher was turned away: %s", exc)
            writer.close()
            return
        finally:
            self._pending.discard(writer)
        if self._closed or self._peer is not None:
            peer.close()
            return
        self._peer = peer
        self.connections += 1
        self._arrived.set()

    async def receive(self) -> list[bytes]:
        """The next message from the publisher (waiting for one to connect).

        Raises:
            ZmtpError: the publisher went away, or broke the protocol (it is dropped; the next
                call waits for another).
        """
        while True:
            await self._arrived.wait()
            peer = self._peer
            if peer is None:
                self._arrived.clear()
                continue
            try:
                return await peer.read_message()
            except (ZmtpError, OSError, asyncio.IncompleteReadError) as exc:
                if self._peer is peer:
                    self._peer = None
                    self._arrived.clear()
                peer.close()
                if isinstance(exc, ZmtpError):
                    raise
                raise ZmtpError(f"the KV event publisher went away: {exc!r}") from exc

    async def aclose(self) -> None:
        self._closed = True
        for writer in list(self._pending):
            writer.close()
        if self._peer is not None:
            self._peer.close()
            self._peer = None
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None


class ZmtpPublisher:
    """A PUB socket dialling one subscriber's address, again every :attr:`retry_seconds` while
    it cannot reach it. A message goes out only once the subscriber's subscription matches its
    first frame; before that it is dropped, as ZeroMQ drops it."""

    retry_seconds: ClassVar[float] = 0.1

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self._peer: Optional[_Peer] = None
        self._topics: set[bytes] = set()
        self._subscribed = asyncio.Event()
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        """Begin dialling, in the background."""
        if self._task is None:
            self._task = asyncio.ensure_future(self._dial())

    @property
    def connected(self) -> bool:
        return self._peer is not None and bool(self._topics)

    async def subscribed(self) -> None:
        """Once a subscriber has subscribed."""
        await self._subscribed.wait()

    async def _dial(self) -> None:
        while True:
            try:
                reader, writer = await asyncio.open_connection(self.host, self.port)
            except OSError:
                await asyncio.sleep(self.retry_seconds)
                continue
            try:
                peer = await _Peer.handshake(reader, writer, b"PUB",
                                             frozenset({b"SUB", b"XSUB"}))
                self._peer = peer
                await self._follow(peer)
            except (ZmtpError, OSError, asyncio.IncompleteReadError) as exc:
                _LOG.debug("the KV event subscriber went away: %r", exc)
            finally:
                self._peer = None
                self._topics.clear()
                self._subscribed.clear()
                writer.close()
            await asyncio.sleep(self.retry_seconds)

    async def _follow(self, peer: _Peer) -> None:
        """Read the subscriber's (un)subscriptions until it goes away: messages (ZMTP 3.0) or
        commands (3.1)."""

        def on_command(name: bytes, data: bytes) -> None:
            if name in (b"SUBSCRIBE", b"CANCEL"):
                self._subscription(name == b"SUBSCRIBE", data)

        peer.on_command = on_command
        while True:
            for frame in await peer.read_message():
                if frame[:1] in (b"\x00", b"\x01"):
                    self._subscription(frame[:1] == b"\x01", frame[1:])

    def _subscription(self, on: bool, topic: bytes) -> None:
        if on:
            self._topics.add(topic)
            self._subscribed.set()
        else:
            self._topics.discard(topic)

    async def publish(self, frames: Sequence[bytes]) -> bool:
        """Send one message; whether it went out (a subscriber whose subscription is a prefix
        of its first frame)."""
        peer = self._peer
        if peer is None or not frames or not any(frames[0].startswith(t) for t in self._topics):
            return False
        peer.write_message(frames)
        try:
            await peer.writer.drain()
        except OSError:
            return False
        return True

    async def aclose(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        if self._peer is not None:
            self._peer.close()
