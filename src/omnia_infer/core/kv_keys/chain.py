"""``KeyChain``: the ``kv.v1`` chained block keys in Python (D25), the oracle every other
implementation is checked against; and ``PackedKeys``, keys that keep their packed bytes.

A model's chain starts at a seed (``blake2b-64(b"omnia.kv.v1\\x1f" + model + b"\\x1f" +
str(block_tokens))``); each full block's key is ``blake2b-64(parent as 8 big-endian bytes + its
token ids as uint32 little-endian)``. A token id outside ``[0, 2**32)`` ends the chain; a
partial last block has no key.
"""

from __future__ import annotations

import array
import hashlib
import struct
import sys
from typing import Sequence

_UINT32 = 2 ** 32


class PackedKeys(tuple):
    """Block keys as a tuple of ints that also keeps them packed (:attr:`packed`, 8 big-endian
    bytes each), so an index that reads bytes takes them unconverted."""

    packed: bytes

    @classmethod
    def of(cls, data: bytes) -> PackedKeys:
        """``data``'s keys.

        Raises:
            ValueError: not a whole number of 8-byte keys.
        """
        if len(data) % 8:
            raise ValueError(f"packed kv.v1 keys are 8 bytes each, not {len(data)} bytes")
        keys = cls(struct.unpack(f">{len(data) // 8}Q", data))
        keys.packed = bytes(data)
        return keys


class KeyChain:
    """The seed, one block's key, and a prompt's keys."""

    @staticmethod
    def model_bytes(model: str) -> bytes:
        """``model`` as its seed hashes it: UTF-8 (a lone surrogate kept)."""
        return model.encode("utf-8", "surrogatepass")

    @staticmethod
    def seed(model: str, block_tokens: int) -> int:
        """The chain's start for ``model`` at ``block_tokens`` tokens a block."""
        data = (b"omnia.kv.v1\x1f" + KeyChain.model_bytes(model) + b"\x1f"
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
    def of(cls, model: str, block_tokens: int, tokens: Sequence[int],
           max_blocks: int) -> tuple[int, ...]:
        """The keys of ``tokens``' leading full blocks, at most ``max_blocks``; the chain ends
        before a block holding an id that is not a uint32 (or a bool)."""
        if block_tokens <= 0:
            return ()
        if type(tokens) is array.array and tokens.typecode == "I" and tokens.itemsize == 4:
            return cls._of_packed(cls.seed(model, block_tokens), block_tokens, tokens,
                                  max_blocks)
        keys: list[int] = []
        parent = cls.seed(model, block_tokens)
        for index in range(min(len(tokens) // block_tokens, max_blocks)):
            block = tokens[index * block_tokens:(index + 1) * block_tokens]
            if any(isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < _UINT32
                   for t in block):
                break
            parent = cls.chain(parent, block)
            keys.append(parent)
        return tuple(keys)

    @staticmethod
    def _of_packed(parent: int, block_tokens: int, tokens: array.array,
                   max_blocks: int) -> tuple[int, ...]:
        """:meth:`of` for ids already uint32 (an ``array('I')``): packed once, the same
        keys."""
        count = min(len(tokens) // block_tokens, max_blocks)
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
