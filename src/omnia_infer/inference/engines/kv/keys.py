"""``BlockKeys``: omnia's own key for a KV block (``kv.v1``, D25), computed from the block's
token ids, so the gateway never reproduces an engine's own block hashes.

A model's chain starts at a seed (``blake2b-64(b"omnia.kv.v1\\x1f" + model + b"\\x1f" +
str(block_tokens))``); each full block's key is ``blake2b-64(parent as 8 big-endian bytes + its
token ids as uint32 little-endian)``, the parent being the block before it (the seed for
the first). Two prompts share a leading key exactly as far as they share their leading full
blocks. A token id outside ``[0, 2**32)`` ends the chain; a partial last block has no key.

Since 1.1 (D43) a prompt's keys come from the selected ``KvKeys`` implementation
(``core/kv_keys``: Rust where the ``omnia-infer-kv`` wheel imports, else omnia-infer's own
Python, which decides the same). Keys also travel packed (:meth:`BlockKeys.packed`): 8
big-endian bytes each, which a lane sends; :meth:`BlockKeys.unpack` reads them back as a
``PackedKeys``, a tuple of the keys that keeps their bytes for an index that reads those.
"""

from __future__ import annotations

import re
import struct
from typing import ClassVar, Sequence

from omnia_infer.core.kv_keys import KeyChain, KvKeysSelector, PackedKeys

_HEX = re.compile(r"[0-9a-fA-F]{16}")


class BlockKeys:
    """The ``kv.v1`` block keys: 64-bit values, written as 16 hex digits."""

    #: At most this many blocks of a prompt are keyed (32k tokens at 16 a block).
    MAX_BLOCKS: ClassVar[int] = 2048

    seed = staticmethod(KeyChain.seed)
    chain = staticmethod(KeyChain.chain)

    @classmethod
    def of(cls, model: str, block_tokens: int, tokens: Sequence[int]) -> tuple[int, ...]:
        """The keys of ``tokens``' leading full blocks, at most :attr:`MAX_BLOCKS`; the chain
        ends before a block holding an id that is not a uint32 (or a bool)."""
        return KvKeysSelector.selected().keys_of(model, block_tokens, tokens, cls.MAX_BLOCKS)

    @classmethod
    def packed(cls, model: str, block_tokens: int, tokens: Sequence[int]) -> bytes:
        """:meth:`of`'s keys as 8 big-endian bytes each (what a lane sends)."""
        return KvKeysSelector.selected().packed_of(model, block_tokens, tokens, cls.MAX_BLOCKS)

    @staticmethod
    def unpack(data: bytes) -> PackedKeys:
        """Keys packed by :meth:`packed`, which keep ``data`` as their ``packed``.

        Raises:
            ValueError: not a whole number of 8-byte keys.
        """
        return PackedKeys.of(data)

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
