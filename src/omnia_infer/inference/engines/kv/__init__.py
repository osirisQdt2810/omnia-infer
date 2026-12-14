"""An engine's KV events, from its own wire to ``omnia.kv.v1`` (§6.6, D25): where an engine
publishes them, how its batches read, and omnia's own block keys. Imports only ``core``.

    keys.py       BlockKeys: omnia's chained block key over a block's token ids (through
                  core/kv_keys, D43); PackedKeys (core's) re-exported
    events.py     the ``kv.v1`` messages (Medium, BlocksStored, BlocksRemoved, AllCleared,
                  KvEvent, ReplicaKvEvents, KvEventBatch, KvAck), KvPaths and KV_WIRE
    source.py     EngineKvEvents: where a replica's engine publishes them, and tokenises
    unpacker.py   MsgUnpacker, MsgPacker: the MessagePack subset engines write
    zmtp.py       ZmtpSubscriber, ZmtpPublisher, ZmtpError: ZMTP 3.0 on asyncio streams
    batches.py    StoredBlocks, RemovedBlocks, ClearedBlocks, VllmBatchReader, BATCH_FORMATS
"""

from omnia_infer.core.kv_keys import PackedKeys
from omnia_infer.inference.engines.kv.batches import (
    BATCH_FORMATS,
    ClearedBlocks,
    RemovedBlocks,
    StoredBlocks,
    VllmBatchReader,
)
from omnia_infer.inference.engines.kv.events import (
    KV_WIRE,
    AllCleared,
    BlocksRemoved,
    BlocksStored,
    KvAck,
    KvEvent,
    KvEventBatch,
    KvPaths,
    Medium,
    ReplicaKvEvents,
)
from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.engines.kv.source import EngineKvEvents
from omnia_infer.inference.engines.kv.unpacker import MsgPacker, MsgUnpacker
from omnia_infer.inference.engines.kv.zmtp import ZmtpError, ZmtpPublisher, ZmtpSubscriber

__all__ = ["BATCH_FORMATS", "KV_WIRE", "AllCleared", "BlockKeys", "BlocksRemoved",
           "BlocksStored", "ClearedBlocks", "EngineKvEvents", "KvAck", "KvEvent",
           "KvEventBatch", "KvPaths", "Medium", "MsgPacker", "MsgUnpacker", "PackedKeys",
           "RemovedBlocks",
           "ReplicaKvEvents", "StoredBlocks", "VllmBatchReader", "ZmtpError", "ZmtpPublisher",
           "ZmtpSubscriber"]
