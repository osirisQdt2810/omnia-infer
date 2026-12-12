"""``BlockKeys``: omnia's own key for a KV block (``kv.v1``, D25), computed from the block's
token ids, so the gateway never reproduces an engine's own block hashes.

A model's chain starts at a seed (``blake2b-64(b"omnia.kv.v1\\x1f" + model + b"\\x1f" +
str(block_tokens))``); each full block's key is ``blake2b-64(parent as 8 big-endian bytes +
its token ids as uint32 little-endian)``, the parent being the block before it (the seed for
the first). Two prompts share a leading key exactly as far as they share their leading full
blocks. A token id outside ``[0, 2**32)`` ends the chain; a partial last block has no key.
"""

from __future__ import annotations

import array
import hashlib
import re
import struct
import sys
from typing import ClassVar, Sequence

_UINT32 = 2 ** 32
_HEX = re.compile(r"[0-9a-fA-F]{16}")


class BlockKeys:
    """The ``kv.v1`` block keys: 64-bit values, written as 16 hex digits."""

    #: At most this many blocks of a prompt are keyed (32k tokens at 16 a block).
    MAX_BLOCKS: ClassVar[int] = 2048

    @staticmethod
    def seed(model: str, block_tokens: int) -> int:
        """The chain's start for ``model`` at ``block_tokens`` tokens a block."""
        data = (b"omnia.kv.v1\x1f" + model.encode("utf-8", "surrogatepass") + b"\x1f"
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
