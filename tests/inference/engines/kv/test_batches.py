"""``VllmBatchReader``: vLLM 0.16's ``KVEventBatch`` read into one shape (the layout read from
``vllm/distributed/kv_events.py`` of the pinned engine)."""

from __future__ import annotations

import pytest

from omnia_infer.inference.engines.kv.batches import (
    BATCH_FORMATS,
    ClearedBlocks,
    RemovedBlocks,
    StoredBlocks,
    VllmBatchReader,
)
from omnia_infer.inference.engines.kv.unpacker import MsgPacker

READER = VllmBatchReader()
H1, H2 = b"\x01" * 32, b"\x02" * 32


def _batch(*events, rank=None) -> bytes:
    batch = [1765432100.25, list(events)]
    if rank is not None:
        batch.append(rank)
    return MsgPacker.pack(batch)


def test_a_stored_removed_and_cleared_batch_is_read_in_order():
    payload = _batch(["BlockStored", [H1, H2], None, list(range(32)), 16, None, None, None],
                     ["BlockRemoved", [H1], "GPU"], ["AllBlocksCleared"])
    assert READER.read(payload) == [
        StoredBlocks((H1, H2), None, tuple(range(32)), 16, False, "gpu"),
        RemovedBlocks((H1,), "gpu"), ClearedBlocks()]


def test_trailing_fields_may_be_absent_and_extra_ones_are_ignored():
    short = _batch(["BlockStored", [7], 6, [1, 2], 2], ["BlockRemoved", [7]])
    assert READER.read(short) == [StoredBlocks((7,), 6, (1, 2), 2), RemovedBlocks((7,))]
    long = _batch(["BlockStored", [7], None, [1, 2], 2, None, "CPU", None, "future"])
    assert READER.read(long)[0].medium == "cpu"


def test_int_hashes_and_a_data_parallel_rank_are_read():
    payload = _batch(["BlockStored", [11, 12], 10, [1, 2, 3, 4], 2, None, "GPU", None], rank=0)
    assert READER.read(payload)[0].engine_hashes == (11, 12)


def test_a_lora_block_is_marked_by_its_id_or_its_name():
    by_id = _batch(["BlockStored", [1], None, [1, 2], 2, 3, None, None])
    by_name = _batch(["BlockStored", [1], None, [1, 2], 2, None, None, "adapter"])
    assert READER.read(by_id)[0].lora and READER.read(by_name)[0].lora


def test_an_unknown_event_kind_is_skipped():
    assert READER.read(_batch(["BlockMoved", [1]], ["AllBlocksCleared"])) == [ClearedBlocks()]


@pytest.mark.parametrize("payload", [
    b"\xc1", MsgPacker.pack({"ts": 1}), MsgPacker.pack([1.0]), MsgPacker.pack([1.0, 5]),
    _batch("BlockStored"), _batch([]), _batch([3, 4]),
    _batch(["BlockStored", "not a list", None, [1], 1]),
    _batch(["BlockStored", [1], "parent", [1], 1]),
    _batch(["BlockStored", [1], None, [1.5], 1]),
    _batch(["BlockStored", [1], None, [1], 0]),
    _batch(["BlockRemoved", [1], 5]),
], ids=range(12))
def test_a_malformed_batch_is_a_value_error(payload):
    with pytest.raises(ValueError):
        READER.read(payload)


def test_the_formats_are_a_table():
    assert isinstance(BATCH_FORMATS["vllm"](), VllmBatchReader)
