"""An engine's KV event batches, read into one shape before an agent keys them (D12, D25).
The engine's own hashes stay opaque: an agent only maps each one to the omnia key it computes
from the block's tokens.

Holds: ``StoredBlocks``, ``RemovedBlocks``, ``ClearedBlocks`` (the engine's events, its hashes
as they came), ``VllmBatchReader`` (vLLM's ``KVEventBatch``, MessagePack) and
:data:`BATCH_FORMATS` (each format's reader, by the name a launch gives it).

vLLM 0.16 writes a batch as an array ``[ts, events, data_parallel_rank?]`` and each event as a
tagged array: ``["BlockStored", block_hashes, parent_block_hash, token_ids, block_size, lora_id,
medium, lora_name]``, ``["BlockRemoved", block_hashes, medium]``, ``["AllBlocksCleared"]``. A
hash is bytes (sha256) or an int (``VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES``); a medium of None is
the GPU. Trailing fields may be absent (read as None) and fields beyond the known ones are
ignored; an event of a kind not known here is skipped.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, ClassVar, Hashable, Mapping, Optional, Union

from omnia_infer.inference.engines.kv.unpacker import MsgUnpacker


@dataclasses.dataclass(frozen=True)
class StoredBlocks:
    """Full blocks now held: their hashes in order, the hash of the block before the first
    (None: the first starts a prompt), their tokens (``block_tokens`` each, in order)."""

    engine_hashes: tuple[Hashable, ...]
    parent: Optional[Hashable]
    tokens: tuple[int, ...]
    block_tokens: int
    #: Stored under a LoRA adapter: never keyed (its tokens alone do not say what it holds).
    lora: bool = False
    #: ``gpu``, ``cpu`` or ``disk``; another name as the engine wrote it, lowercased.
    medium: str = "gpu"


@dataclasses.dataclass(frozen=True)
class RemovedBlocks:
    """Blocks no longer held in ``medium``."""

    engine_hashes: tuple[Hashable, ...]
    medium: str = "gpu"


@dataclasses.dataclass(frozen=True)
class ClearedBlocks:
    """Every block is gone (a cache reset, or the engine slept)."""


EngineEvent = Union[StoredBlocks, RemovedBlocks, ClearedBlocks]


class VllmBatchReader:
    """vLLM's ``KVEventBatch`` (``msgspec``, ``array_like``, events tagged by class name)."""

    def read(self, payload: bytes) -> list[EngineEvent]:
        """The events of one batch, in order.

        Raises:
            ValueError: not MessagePack, or not a batch of known events as vLLM writes them.
        """
        batch = MsgUnpacker.unpack(payload)
        if not isinstance(batch, list) or len(batch) < 2 or not isinstance(batch[1], list):
            raise ValueError("a vLLM KV event batch is an array [ts, events, ...]")
        out: list[EngineEvent] = []
        for raw in batch[1]:
            if not isinstance(raw, list) or not raw or not isinstance(raw[0], str):
                raise ValueError("a vLLM KV event is a tagged array")
            reader = self._EVENTS.get(raw[0])
            if reader is not None:
                out.append(getattr(self, reader)(raw[1:]))
        return out

    @staticmethod
    def _at(fields: list, index: int) -> Any:
        return fields[index] if index < len(fields) else None

    @classmethod
    def _stored(cls, fields: list) -> StoredBlocks:
        hashes, parent = cls._hashes(cls._at(fields, 0)), cls._at(fields, 1)
        tokens, size = cls._at(fields, 2), cls._at(fields, 3)
        if parent is not None and not cls._is_hash(parent):
            raise ValueError("BlockStored: parent_block_hash is not a hash")
        if not isinstance(tokens, list) or not all(cls._is_int(t) for t in tokens):
            raise ValueError("BlockStored: token_ids is not a list of ints")
        if not cls._is_int(size) or size <= 0:
            raise ValueError("BlockStored: block_size is not a positive int")
        lora_id, lora_name = cls._at(fields, 4), cls._at(fields, 6)
        return StoredBlocks(hashes, parent, tuple(tokens), size,
                            lora=lora_id is not None or lora_name is not None,
                            medium=cls._medium(cls._at(fields, 5)))

    @classmethod
    def _removed(cls, fields: list) -> RemovedBlocks:
        return RemovedBlocks(cls._hashes(cls._at(fields, 0)), cls._medium(cls._at(fields, 1)))

    @staticmethod
    def _cleared(fields: list) -> ClearedBlocks:
        return ClearedBlocks()

    @classmethod
    def _hashes(cls, raw: Any) -> tuple[Hashable, ...]:
        if not isinstance(raw, list) or not all(cls._is_hash(h) for h in raw):
            raise ValueError("block_hashes is not a list of hashes")
        return tuple(raw)

    @classmethod
    def _is_hash(cls, value: Any) -> bool:
        return isinstance(value, bytes) or cls._is_int(value)

    @staticmethod
    def _is_int(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    @staticmethod
    def _medium(raw: Any) -> str:
        if raw is None:
            return "gpu"
        if not isinstance(raw, str):
            raise ValueError("medium is not a string")
        return raw.lower()

    #: Each event's tag -> the method that reads its fields (a table; an unknown tag is
    #: skipped).
    _EVENTS: ClassVar[Mapping[str, str]] = {"BlockStored": "_stored",
                                            "BlockRemoved": "_removed",
                                            "AllBlocksCleared": "_cleared"}

#: Each format's batch reader, by the name ``EngineKvEvents.format`` gives it.
BATCH_FORMATS: Mapping[str, Callable[[], VllmBatchReader]] = {"vllm": VllmBatchReader}
