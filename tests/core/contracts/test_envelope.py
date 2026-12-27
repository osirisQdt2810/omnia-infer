"""``Envelope``: one Connect-style frame per message on an asyncio stream (D30)."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.core.contracts.envelope import Envelope, EnvelopeError, FrameTooLarge


def _reader(*parts: bytes, eof: bool = True) -> asyncio.StreamReader:
    reader = asyncio.StreamReader()
    for part in parts:
        reader.feed_data(part)
    if eof:
        reader.feed_eof()
    return reader


async def test_a_frame_round_trips_and_a_clean_end_reads_as_none():
    reader = _reader(Envelope.frame(b'{"ping":{"seq":1}}'), Envelope.frame(b""))
    assert await Envelope.read(reader) == b'{"ping":{"seq":1}}'
    assert await Envelope.read(reader) == b""
    assert await Envelope.read(reader) is None


async def test_a_frame_arriving_byte_by_byte_reads_whole():
    data = Envelope.frame(b"hello")
    reader = asyncio.StreamReader()
    reading = asyncio.ensure_future(Envelope.read(reader))
    for byte in data:
        reader.feed_data(bytes([byte]))
        await asyncio.sleep(0)
    assert await reading == b"hello"


@pytest.mark.parametrize("data", [b"\x00\x00", Envelope.frame(b"hello")[:7]],
                         ids=["inside-the-head", "inside-the-payload"])
async def test_an_end_inside_a_frame_breaks_the_stream(data):
    with pytest.raises(EnvelopeError, match="ended inside"):
        await Envelope.read(_reader(data))


async def test_a_reserved_flag_or_an_oversize_frame_is_refused_from_its_head():
    with pytest.raises(EnvelopeError, match="reserved flags 0x02"):
        await Envelope.read(_reader(b"\x02\x00\x00\x00\x01x"))
    head = b"\x00" + (Envelope.MAX_BYTES + 1).to_bytes(4, "big")
    with pytest.raises(EnvelopeError, match="at most"):
        await Envelope.read(_reader(head, eof=False))


async def test_write_queues_one_frame_on_the_writer():
    class Writer:
        def __init__(self) -> None:
            self.data = b""

        def write(self, data: bytes) -> None:
            self.data += data

    writer = Writer()
    Envelope.write(writer, b"ab")  # type: ignore[arg-type]
    assert writer.data == b"\x00\x00\x00\x00\x02ab"
    with pytest.raises(FrameTooLarge):
        Envelope.write(writer, b" " * (Envelope.MAX_BYTES + 1))  # type: ignore[arg-type]


def test_a_payload_too_large_to_send_is_the_senders_error_not_a_broken_stream():
    with pytest.raises(FrameTooLarge, match="at most") as caught:
        Envelope.frame(b"x" * (Envelope.MAX_BYTES + 1))
    assert not isinstance(caught.value, ConnectionError)
    assert len(Envelope.frame(b"x" * Envelope.MAX_BYTES)) == Envelope.MAX_BYTES + 5
