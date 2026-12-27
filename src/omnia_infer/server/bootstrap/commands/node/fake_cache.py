"""``FakePrefixCache``: a fake engine's prefix cache, kept as vLLM keeps its own (D25): full blocks
of a prompt's tokens, each hashed with its parent under a seed drawn per process (so its hashes
mean nothing outside it), least recently used first out, a hit only as a leading run of blocks;
and every change published as vLLM 0.16 publishes it (MessagePack ``KVEventBatch`` over a ZMTP
PUB socket that dials the agent).
"""

from __future__ import annotations

import collections
import hashlib
import os
import time
from typing import Optional, Sequence

from omnia_infer.inference.engines.kv.unpacker import MsgPacker
from omnia_infer.inference.engines.kv.zmtp import ZmtpPublisher


class FakePrefixCache:
    """``capacity`` blocks of ``block_tokens`` tokens; :meth:`serve` says how many of a
    prompt's tokens were cached and stores the rest, queueing the events it caused."""

    def __init__(self, capacity: int, block_tokens: int = 16,
                 publisher: Optional[ZmtpPublisher] = None, topic: bytes = b"") -> None:
        self.capacity = capacity
        self.block_tokens = block_tokens
        self.publisher = publisher
        self.topic = topic
        self._seed = os.urandom(16)
        #: Block hash -> None, least recently used first.
        self.held: collections.OrderedDict[bytes, None] = collections.OrderedDict()
        self._sequence = 0
        self._events: list[list] = []

    def hashes(self, tokens: Sequence[int]) -> list[bytes]:
        """Each full block's hash, chained to the one before."""
        out: list[bytes] = []
        parent = self._seed
        size = self.block_tokens
        for index in range(len(tokens) // size):
            block = tokens[index * size:(index + 1) * size]
            parent = hashlib.sha256(parent + b"".join(t.to_bytes(4, "little")
                                                      for t in block)).digest()
            out.append(parent)
        return out

    def serve(self, tokens: Sequence[int]) -> int:
        """The prompt's cached tokens (its leading run of blocks held); its blocks are stored
        or touched, and what that evicts is removed (events queued for :meth:`flush`)."""
        hashes = self.hashes(tokens)[:self.capacity]
        hits = 0
        for block in hashes:
            if block not in self.held:
                break
            hits += 1
        for block in reversed(hashes[:hits]):  # the leading blocks are the last to go
            self.held.move_to_end(block)
        if hits < len(hashes):
            size = self.block_tokens
            parent = hashes[hits - 1] if hits else None
            new = hashes[hits:]
            self._events.append(["BlockStored", new, parent,
                                 list(tokens[hits * size:len(hashes) * size]), size, None,
                                 "GPU", None])
            for block in reversed(new):
                self.held[block] = None
        evicted = []
        while len(self.held) > self.capacity:
            evicted.append(self.held.popitem(last=False)[0])
        if evicted:
            self._events.append(["BlockRemoved", evicted, "GPU"])
        return hits * self.block_tokens

    def clear(self) -> None:
        self.held.clear()
        self._events.append(["AllBlocksCleared"])

    async def flush(self) -> None:
        """Publish what is queued as one batch (dropped, as ZeroMQ drops it, while no
        subscriber listens: its sequence number is spent all the same)."""
        if not self._events:
            return
        events, self._events = self._events, []
        sequence, self._sequence = self._sequence, self._sequence + 1
        if self.publisher is not None:
            payload = MsgPacker.pack([time.time(), events, 0])
            await self.publisher.publish([self.topic, sequence.to_bytes(8, "big"), payload])
