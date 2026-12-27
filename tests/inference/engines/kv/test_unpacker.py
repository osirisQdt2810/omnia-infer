"""``MsgUnpacker``/``MsgPacker``: the MessagePack subset an engine's KV events are written in."""

from __future__ import annotations

import struct

import pytest

from omnia_infer.inference.engines.kv.unpacker import MsgPacker, MsgUnpacker

#: Each value and the exact bytes MessagePack writes it as (the smallest form).
CASES = [
    (None, b"\xc0"), (False, b"\xc2"), (True, b"\xc3"),
    (0, b"\x00"), (127, b"\x7f"), (-1, b"\xff"), (-32, b"\xe0"),
    (128, b"\xcc\x80"), (256, b"\xcd\x01\x00"), (65536, b"\xce\x00\x01\x00\x00"),
    (2 ** 32, b"\xcf\x00\x00\x00\x01\x00\x00\x00\x00"), (-33, b"\xd0\xdf"),
    (-129, b"\xd1\xff\x7f"), (-32769, b"\xd2\xff\xff\x7f\xff"),
    (-(2 ** 31) - 1, b"\xd3\xff\xff\xff\xff\x7f\xff\xff\xff"),
    (1.5, b"\xcb" + struct.pack(">d", 1.5)),
    ("", b"\xa0"), ("a" * 31, b"\xbf" + b"a" * 31), ("a" * 32, b"\xd9\x20" + b"a" * 32),
    ("a" * 256, b"\xda\x01\x00" + b"a" * 256),
    (b"\x01", b"\xc4\x01\x01"), (b"x" * 256, b"\xc5\x01\x00" + b"x" * 256),
    ([], b"\x90"), ([1, 2], b"\x92\x01\x02"), (list(range(16)), b"\xdc\x00\x10"
                                                + bytes(range(16))),
    ({}, b"\x80"), ({"a": 1}, b"\x81\xa1a\x01"),
]


@pytest.mark.parametrize(("value", "packed"), CASES, ids=lambda v: repr(v)[:20])
def test_each_value_packs_to_its_bytes_and_back(value, packed):
    assert MsgPacker.pack(value) == packed
    assert MsgUnpacker.unpack(packed) == value


def test_the_wide_forms_and_float32_are_read():
    assert MsgUnpacker.unpack(b"\xca" + struct.pack(">f", 0.5)) == 0.5
    assert MsgUnpacker.unpack(b"\xdd\x00\x00\x00\x01\x05") == [5]
    assert MsgUnpacker.unpack(b"\xde\x00\x01\x01\x02") == {1: 2}
    assert MsgUnpacker.unpack(b"\xdf\x00\x00\x00\x00") == {}
    assert MsgUnpacker.unpack(b"\xdb\x00\x00\x00\x01z") == "z"
    assert MsgUnpacker.unpack(b"\xc6\x00\x00\x00\x01z") == b"z"
    assert MsgUnpacker.unpack(b"\xcd\x00\x05") == 5  # a wider form than needed is still read


def test_a_nested_value_round_trips():
    value = [1.0, [["BlockStored", [b"\x00" * 32, 7], None, list(range(40)), 16, None, "GPU"]],
             3]
    assert MsgUnpacker.unpack(MsgPacker.pack(value)) == value
    assert MsgUnpacker.unpack(MsgPacker.pack((1, 2))) == [1, 2]


@pytest.mark.parametrize("data", [b"", b"\x92\x01", b"\xa3ab", b"\xcd\x01", b"\xc4\x05ab",
                                  b"\xdc\xff\xff", b"\x81\x01", b"\xdf\xff\xff\xff\xff"],
                         ids=repr)
def test_a_truncated_payload_is_a_value_error(data):
    with pytest.raises(ValueError):
        MsgUnpacker.unpack(data)


@pytest.mark.parametrize("data", [b"\xc1", b"\xd4\x01\x02", b"\xc7\x01\x01\x02",
                                  b"\x01\x02", b"\xa2\xff\xfe", b"\x81\x90\x01"], ids=repr)
def test_an_extension_reserved_type_trailing_byte_or_bad_text_is_refused(data):
    with pytest.raises(ValueError):
        MsgUnpacker.unpack(data)


def test_nesting_is_bounded():
    with pytest.raises(ValueError):
        MsgUnpacker.unpack(b"\x91" * 40 + b"\x00")


def test_what_cannot_be_packed_is_refused():
    with pytest.raises(TypeError):
        MsgPacker.pack(object())
    with pytest.raises(ValueError):
        MsgPacker.pack(2 ** 64)
