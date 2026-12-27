"""The gateway channel's framing (D30), ``contracts/conformance/gateway/v1/envelope/``: each
vector is a byte stream (hex) and the payloads a reader must take from it, then whether it must
find the stream broken. Every split of the bytes into two reads gives the same."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from omnia_infer.core.contracts.envelope import Envelope, EnvelopeError, FrameTooLarge

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "gateway" / "v1"
ENVELOPES = sorted((VECTORS / "envelope").glob("*.json"))


async def _read(parts: list[bytes]) -> tuple[list[bytes], bool]:
    reader = asyncio.StreamReader()
    for part in parts:
        reader.feed_data(part)
    reader.feed_eof()
    payloads = []
    while True:
        try:
            payload = await Envelope.read(reader)
        except EnvelopeError:
            return payloads, True
        if payload is None:
            return payloads, False
        payloads.append(payload)


def test_there_are_envelope_vectors_of_both_kinds():
    errors = [json.loads(p.read_text(encoding="utf-8"))["error"] for p in ENVELOPES]
    assert len(ENVELOPES) >= 6 and True in errors and False in errors


@pytest.mark.parametrize("path", ENVELOPES, ids=lambda p: p.stem)
async def test_each_stream_reads_as_its_vector_says_however_it_is_split(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    data = bytes.fromhex(vector["hex"])
    expected = ([p.encode() for p in vector["payloads"]], vector["error"])
    for cut in range(len(data) + 1):
        assert await _read([data[:cut], data[cut:]]) == expected


@pytest.mark.parametrize("path", [p for p in ENVELOPES
                                  if not json.loads(p.read_text(encoding="utf-8"))["error"]],
                         ids=lambda p: p.stem)
def test_each_whole_stream_is_written_byte_for_byte(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    written = b"".join(Envelope.frame(p.encode()) for p in vector["payloads"])
    assert written.hex() == vector["hex"]


def test_a_payload_over_four_mib_is_never_written():
    with pytest.raises(FrameTooLarge):
        Envelope.frame(b" " * (Envelope.MAX_BYTES + 1))
