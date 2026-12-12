"""``Envelope``: one frame of a message stream on an asyncio stream, framed as Connect frames its
streaming messages: a flag byte (``0x00``; every other value is reserved), a big-endian uint32
length, then that many bytes of payload (``omnia.gateway.v1``'s proto3 JSON, D30). Stdlib only.

Holds: ``EnvelopeError`` (a stream that breaks the framing), ``FrameTooLarge`` (a payload this
side may not send) and ``Envelope``.
"""

from __future__ import annotations

import asyncio
from typing import ClassVar, Optional


class EnvelopeError(ConnectionError):
    """The stream broke the framing: a reserved flag, a frame over :attr:`Envelope.MAX_BYTES`, or
    its end inside a frame. The connection cannot be read any further."""


class FrameTooLarge(ValueError):
    """A payload over :attr:`Envelope.MAX_BYTES` that this side was asked to write: nothing was
    written, and the stream is intact (never a ``ConnectionError``: the sender's own message, not
    a broken connection)."""


class Envelope:
    """Reads and writes frames; one frame is one message."""

    #: The largest payload a frame may carry.
    MAX_BYTES: ClassVar[int] = 4 << 20
    _HEAD: ClassVar[int] = 5

    @staticmethod
    async def read(reader: asyncio.StreamReader) -> Optional[bytes]:
        """The next frame's payload; None at a clean end of the stream (between frames).

        Raises:
            EnvelopeError: a reserved flag, a frame over :attr:`MAX_BYTES`, or the stream's end
                inside a frame.
        """
        try:
            head = await reader.readexactly(Envelope._HEAD)
        except asyncio.IncompleteReadError as exc:
            if not exc.partial:
                return None
            raise EnvelopeError("the stream ended inside a frame's head") from None
        flags, length = head[0], int.from_bytes(head[1:], "big")
        if flags:
            raise EnvelopeError(f"a frame with reserved flags {flags:#04x}")
        if length > Envelope.MAX_BYTES:
            raise EnvelopeError(f"a frame of {length} bytes (at most {Envelope.MAX_BYTES})")
        try:
            return await reader.readexactly(length)
        except asyncio.IncompleteReadError:
            raise EnvelopeError("the stream ended inside a frame") from None

    @staticmethod
    def write(writer: asyncio.StreamWriter, payload: bytes) -> None:
        """Queue ``payload`` as one frame (the caller drains when it must).

        Raises:
            FrameTooLarge: ``payload`` is over :attr:`MAX_BYTES`.
        """
        writer.write(Envelope.frame(payload))

    @staticmethod
    def frame(payload: bytes) -> bytes:
        """``payload`` framed.

        Raises:
            FrameTooLarge: it is over :attr:`MAX_BYTES`.
        """
        if len(payload) > Envelope.MAX_BYTES:
            raise FrameTooLarge(f"a frame of {len(payload)} bytes (at most "
                                f"{Envelope.MAX_BYTES})")
        return b"\x00" + len(payload).to_bytes(4, "big") + payload
