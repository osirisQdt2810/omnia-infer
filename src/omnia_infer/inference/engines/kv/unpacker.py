"""A MessagePack subset on the standard library: what an engine's KV events are written in
(vLLM's ``msgspec`` encoder). Read by an agent, so no compiled package is needed (D10's "never
msgpack" is about omnia's own protocols; this is the engine's).

Holds: ``MsgUnpacker`` (bytes to values: nil, bool, int, float, str, bin, array and map; an
extension type, a truncated payload or trailing bytes are a ``ValueError``) and ``MsgPacker``
(the same values back to bytes: the fake engine's publisher and the tests).
"""

from __future__ import annotations

import struct
from typing import Any, ClassVar


class MsgUnpacker:
    """One payload, read front to back; never more nested than :attr:`MAX_DEPTH`."""

    MAX_DEPTH: ClassVar[int] = 32

    def __init__(self, data: bytes) -> None:
        self._data = memoryview(data)
        self._pos = 0

    @classmethod
    def unpack(cls, data: bytes) -> Any:
        """The one value ``data`` holds.

        Raises:
            ValueError: truncated, an extension or reserved type, too deep, or bytes after it.
        """
        reader = cls(data)
        value = reader._value(0)
        if reader._pos != len(reader._data):
            raise ValueError(f"{len(reader._data) - reader._pos} bytes after the value")
        return value

    def _take(self, size: int) -> memoryview:
        end = self._pos + size
        if size < 0 or end > len(self._data):
            raise ValueError("a truncated MessagePack payload")
        chunk = self._data[self._pos:end]
        self._pos = end
        return chunk

    def _uint(self, size: int) -> int:
        return int.from_bytes(self._take(size), "big")

    def _int(self, size: int) -> int:
        return int.from_bytes(self._take(size), "big", signed=True)

    def _value(self, depth: int) -> Any:
        if depth > self.MAX_DEPTH:
            raise ValueError("a MessagePack value nested too deep")
        head = self._uint(1)
        if head <= 0x7F:
            return head
        if head >= 0xE0:
            return head - 0x100
        if 0xA0 <= head <= 0xBF:
            return self._str(head & 0x1F)
        if 0x90 <= head <= 0x9F:
            return self._array(head & 0x0F, depth)
        if 0x80 <= head <= 0x8F:
            return self._map(head & 0x0F, depth)
        reader = self._READERS.get(head)
        if reader is None:
            raise ValueError(f"MessagePack type 0x{head:02x} is not read here")
        return reader(self, depth)

    def _str(self, size: int) -> str:
        try:
            return str(self._take(size), "utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"a MessagePack str that is not UTF-8: {exc}") from None

    def _array(self, size: int, depth: int) -> list:
        if size > len(self._data) - self._pos:  # every item takes a byte at least
            raise ValueError("a truncated MessagePack payload")
        return [self._value(depth + 1) for _ in range(size)]

    def _map(self, size: int, depth: int) -> dict:
        if 2 * size > len(self._data) - self._pos:
            raise ValueError("a truncated MessagePack payload")
        out = {}
        for _ in range(size):
            key = self._value(depth + 1)
            try:
                out[key] = self._value(depth + 1)
            except TypeError:
                raise ValueError("a MessagePack map key that is not hashable") from None
        return out

    _READERS: ClassVar[dict] = {
        0xC0: lambda r, d: None,
        0xC2: lambda r, d: False,
        0xC3: lambda r, d: True,
        0xC4: lambda r, d: bytes(r._take(r._uint(1))),
        0xC5: lambda r, d: bytes(r._take(r._uint(2))),
        0xC6: lambda r, d: bytes(r._take(r._uint(4))),
        0xCA: lambda r, d: struct.unpack(">f", r._take(4))[0],
        0xCB: lambda r, d: struct.unpack(">d", r._take(8))[0],
        0xCC: lambda r, d: r._uint(1),
        0xCD: lambda r, d: r._uint(2),
        0xCE: lambda r, d: r._uint(4),
        0xCF: lambda r, d: r._uint(8),
        0xD0: lambda r, d: r._int(1),
        0xD1: lambda r, d: r._int(2),
        0xD2: lambda r, d: r._int(4),
        0xD3: lambda r, d: r._int(8),
        0xD9: lambda r, d: r._str(r._uint(1)),
        0xDA: lambda r, d: r._str(r._uint(2)),
        0xDB: lambda r, d: r._str(r._uint(4)),
        0xDC: lambda r, d: r._array(r._uint(2), d),
        0xDD: lambda r, d: r._array(r._uint(4), d),
        0xDE: lambda r, d: r._map(r._uint(2), d),
        0xDF: lambda r, d: r._map(r._uint(4), d),
    }


class MsgPacker:
    """Values to MessagePack, in the smallest form, as ``msgspec`` writes them."""

    @classmethod
    def pack(cls, value: Any) -> bytes:
        """``value`` (None, a bool, an int of 64 bits, a float, a str, bytes, a list or tuple,
        a dict) as MessagePack.

        Raises:
            TypeError: a value of another type.
            ValueError: an int beyond 64 bits.
        """
        out = bytearray()
        cls._write(out, value)
        return bytes(out)

    @classmethod
    def _write(cls, out: bytearray, value: Any) -> None:
        if value is None:
            out.append(0xC0)
        elif isinstance(value, bool):
            out.append(0xC3 if value else 0xC2)
        elif isinstance(value, int):
            cls._integer(out, value)
        elif isinstance(value, float):
            out.append(0xCB)
            out += struct.pack(">d", value)
        elif isinstance(value, str):
            data = value.encode("utf-8")
            cls._head(out, len(data), 0xA0, 31, (0xD9, 0xDA, 0xDB))
            out += data
        elif isinstance(value, (bytes, bytearray, memoryview)):
            data = bytes(value)
            cls._head(out, len(data), None, 0, (0xC4, 0xC5, 0xC6))
            out += data
        elif isinstance(value, (list, tuple)):
            cls._head(out, len(value), 0x90, 15, (None, 0xDC, 0xDD))
            for item in value:
                cls._write(out, item)
        elif isinstance(value, dict):
            cls._head(out, len(value), 0x80, 15, (None, 0xDE, 0xDF))
            for key, item in value.items():
                cls._write(out, key)
                cls._write(out, item)
        else:
            raise TypeError(f"{type(value).__name__} has no MessagePack form here")

    @staticmethod
    def _integer(out: bytearray, value: int) -> None:
        if 0 <= value <= 0x7F or -32 <= value < 0:
            out += value.to_bytes(1, "big", signed=value < 0)
            return
        kinds = ((0xCC, 1), (0xCD, 2), (0xCE, 4), (0xCF, 8)) if value >= 0 else \
            ((0xD0, 1), (0xD1, 2), (0xD2, 4), (0xD3, 8))
        for head, size in kinds:
            try:
                data = value.to_bytes(size, "big", signed=value < 0)
            except OverflowError:
                continue
            out.append(head)
            out += data
            return
        raise ValueError(f"{value} does not fit 64 bits")

    @staticmethod
    def _head(out: bytearray, size: int, fix: Any, fix_max: int, heads: tuple) -> None:
        if fix is not None and size <= fix_max:
            out.append(fix | size)
            return
        for head, width in zip(heads, (1, 2, 4), strict=True):
            if head is not None and size < 1 << (8 * width):
                out.append(head)
                out += size.to_bytes(width, "big")
                return
        raise ValueError(f"a length of {size} does not fit MessagePack")
