"""``BlockKeys``: omnia's own key for a KV block (``kv.v1``, D25), computed from the block's
token ids, so the gateway never reproduces an engine's own block hashes.

A model's chain starts at a seed (``blake2b-64(b"omnia.kv.v1\\x1f" + model + b"\\x1f" +
str(block_tokens))``); each full block's key is ``blake2b-64(parent as 8 big-endian bytes +
its token ids as uint32 little-endian)``, the parent being the block before it (the seed for
the first). Two prompts share a leading key exactly as far as they share their leading full
blocks. A token id outside ``[0, 2**32)`` ends the chain; a partial last block has no key.

Since 1.1 (D43) the keys are computed by ``omnia_infer_kv`` (Rust) when it is installed, for
token ids given as a list, a tuple or an ``array('I')``; this module's own code is the fallback
and the oracle, and decides the same. Keys also travel packed (:meth:`BlockKeys.packed`): 8
big-endian bytes each, which a lane sends; :meth:`BlockKeys.unpack` reads them back as a
``PackedKeys``, a tuple of the keys that keeps their bytes, so the native index reads those
as they are and the Python one the ints.

Holds: ``PackedKeys`` and ``BlockKeys``.
"""

from __future__ import annotations

import array
import hashlib
import re
import struct
import sys
from typing import ClassVar, Sequence

from omnia_infer.core.native import NativeKv

_UINT32 = 2 ** 32
_HEX = re.compile(r"[0-9a-fA-F]{16}")


class PackedKeys(tuple):
    """Block keys as a tuple of ints that also keeps them packed (:attr:`packed`, 8 big-endian
    bytes each): what :meth:`BlockKeys.unpack` answers."""

    packed: bytes


class BlockKeys:
    """The ``kv.v1`` block keys: 64-bit values, written as 16 hex digits."""

    #: At most this many blocks of a prompt are keyed (32k tokens at 16 a block).
    MAX_BLOCKS: ClassVar[int] = 2048

    @staticmethod
    def seed(model: str, block_tokens: int) -> int:
        """The chain's start for ``model`` at ``block_tokens`` tokens a block."""
        data = (b"omnia.kv.v1\x1f" + BlockKeys.model_bytes(model) + b"\x1f"
                + str(block_tokens).encode())
        return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")

    @staticmethod
    def chain(parent: int, tokens: Sequence[int]) -> int:
        """The key of one full block of ``tokens`` after ``parent``.

        Raises:
            ValueError: a token id outside ``[0, 2**32)``.
        """
        try:
            packed = struct.pack(f"<{len(tokens)}I", *tokens)
        except struct.error:
            raise ValueError("a token id is not a uint32") from None
        digest = hashlib.blake2b(parent.to_bytes(8, "big") + packed, digest_size=8)
        return int.from_bytes(digest.digest(), "big")

    @classmethod
    def of(cls, model: str, block_tokens: int, tokens: Sequence[int]) -> tuple[int, ...]:
        """The keys of ``tokens``' leading full blocks, at most :attr:`MAX_BLOCKS`; the chain
        ends before a block holding an id that is not a uint32 (or a bool)."""
        if block_tokens <= 0:
            return ()
        native = NativeKv.load()
        if native is not None and cls._native_reads(block_tokens, tokens):
            return native.keys_of(cls.model_bytes(model), block_tokens, tokens, cls.MAX_BLOCKS)
        if type(tokens) is array.array and tokens.typecode == "I" and tokens.itemsize == 4:
            return cls._of_packed(cls.seed(model, block_tokens), block_tokens, tokens)
        keys: list[int] = []
        parent = cls.seed(model, block_tokens)
        for index in range(min(len(tokens) // block_tokens, cls.MAX_BLOCKS)):
            block = tokens[index * block_tokens:(index + 1) * block_tokens]
            if any(isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < _UINT32
                   for t in block):
                break
            parent = cls.chain(parent, block)
            keys.append(parent)
        return tuple(keys)

    @classmethod
    def packed(cls, model: str, block_tokens: int, tokens: Sequence[int]) -> bytes:
        """:meth:`of`'s keys as 8 big-endian bytes each (what a lane sends)."""
        native = NativeKv.load()
        if native is not None and block_tokens > 0 and cls._native_reads(block_tokens, tokens):
            return native.packed_of(cls.model_bytes(model), block_tokens, tokens, cls.MAX_BLOCKS)
        keys = cls.of(model, block_tokens, tokens)
        return struct.pack(f">{len(keys)}Q", *keys)

    @staticmethod
    def unpack(data: bytes) -> PackedKeys:
        """Keys packed by :meth:`packed`, which keep ``data`` as their :attr:`PackedKeys.packed`.

        Raises:
            ValueError: not a whole number of 8-byte keys.
        """
        if len(data) % 8:
            raise ValueError(f"packed kv.v1 keys are 8 bytes each, not {len(data)} bytes")
        keys = PackedKeys(struct.unpack(f">{len(data) // 8}Q", data))
        keys.packed = bytes(data)
        return keys

    @staticmethod
    def _native_reads(block_tokens: int, tokens: Sequence[int]) -> bool:
        """Whether the native module reads ``tokens`` as this module would: a list, a tuple
        or an ``array('I')``, in blocks a uint32 counts."""
        kind = type(tokens)
        return block_tokens < _UINT32 and (kind is list or kind is tuple or (
            kind is array.array and tokens.typecode == "I" and tokens.itemsize == 4))

    @staticmethod
    def model_bytes(model: str) -> bytes:
        """``model`` as its seed hashes it: UTF-8 (a lone surrogate kept)."""
        return model.encode("utf-8", "surrogatepass")

    @classmethod
    def _of_packed(cls, parent: int, block_tokens: int, tokens: array.array) -> tuple[int, ...]:
        """:meth:`of` for ids already uint32 (an ``array('I')``): packed once, the same
        keys."""
        count = min(len(tokens) // block_tokens, cls.MAX_BLOCKS)
        packed = tokens[:count * block_tokens]
        if sys.byteorder == "big":
            packed.byteswap()
        data, width = packed.tobytes(), block_tokens * 4
        keys = []
        blake2b, from_bytes = hashlib.blake2b, int.from_bytes
        for start in range(0, count * width, width):
            parent = from_bytes(blake2b(parent.to_bytes(8, "big") + data[start:start + width],
                                        digest_size=8).digest(), "big")
            keys.append(parent)
        return tuple(keys)

    @staticmethod
    def hex(key: int) -> str:
        """``key`` as written on the wire: 16 lowercase hex digits."""
        return f"{key:016x}"

    @staticmethod
    def parse(text: str) -> int:
        """A key written as :meth:`hex` writes it.

        Raises:
            ValueError: not 16 hex digits.
        """
        if not isinstance(text, str) or _HEX.fullmatch(text) is None:
            raise ValueError(f"a kv.v1 key is 16 hex digits, not {text!r}")
        return int(text, 16)

    @classmethod
    def parse_packed(cls, texts: Sequence[str]) -> bytes:
        """Keys written as :meth:`hex` writes them, packed (8 big-endian bytes each) in one
        pass: what an index stores fastest.

        Raises:
            ValueError: one is not 16 hex digits.
        """
        try:
            data = bytes.fromhex("".join(texts))
        except (TypeError, ValueError):
            data = b""
        # 16 characters each and 8 bytes each: every character was a hex digit (no space).
        if len(data) == 8 * len(texts) and all(len(text) == 16 for text in texts):
            return data
        return struct.pack(f">{len(texts)}Q", *(cls.parse(text) for text in texts))
