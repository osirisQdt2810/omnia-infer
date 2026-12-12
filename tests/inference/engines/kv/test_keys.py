"""``BlockKeys``: omnia's chained block keys (D25), against an independent reading of the rule in
``kv.proto`` and the key vectors."""

from __future__ import annotations

import hashlib
import struct

import pytest

from omnia_infer.inference.engines.kv import BlockKeys


def _blake(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


def test_the_seed_and_the_chain_follow_the_written_rule():
    seed = _blake(b"omnia.kv.v1\x1fqwen\x1f4")
    first = _blake(seed.to_bytes(8, "big") + struct.pack("<4I", 1, 2, 3, 4))
    second = _blake(first.to_bytes(8, "big") + struct.pack("<4I", 5, 6, 7, 8))
    assert BlockKeys.seed("qwen", 4) == seed
    assert BlockKeys.of("qwen", 4, [1, 2, 3, 4, 5, 6, 7, 8]) == (first, second)


def test_only_full_blocks_have_a_key():
    tokens = list(range(10))
    assert len(BlockKeys.of("m", 4, tokens)) == 2
    assert BlockKeys.of("m", 4, tokens[:3]) == ()
    assert BlockKeys.of("m", 0, tokens) == ()


def test_two_prompts_share_keys_exactly_as_far_as_their_blocks():
    a = BlockKeys.of("m", 2, [1, 2, 3, 4, 5, 6])
    b = BlockKeys.of("m", 2, [1, 2, 3, 9, 5, 6])
    assert a[0] == b[0] and a[1] != b[1] and a[2] != b[2]


def test_the_model_and_the_block_size_seed_the_chain():
    tokens = [1, 2, 3, 4]
    assert BlockKeys.of("a", 2, tokens) != BlockKeys.of("b", 2, tokens)
    assert BlockKeys.of("a", 2, tokens)[1] != BlockKeys.of("a", 4, tokens)[0]


def test_an_id_out_of_range_ends_the_chain():
    assert len(BlockKeys.of("m", 2, [1, 2, 3, 2 ** 32, 5, 6])) == 1
    assert len(BlockKeys.of("m", 2, [1, -1, 3, 4])) == 0
    assert len(BlockKeys.of("m", 2, [1, True, 3, 4])) == 0
    with pytest.raises(ValueError):
        BlockKeys.chain(0, [2 ** 32])


def test_at_most_max_blocks_are_keyed(monkeypatch):
    monkeypatch.setattr(BlockKeys, "MAX_BLOCKS", 3)
    assert len(BlockKeys.of("m", 1, list(range(10)))) == 3


def test_a_key_is_written_as_16_hex_digits_and_read_back():
    assert BlockKeys.hex(255) == "00000000000000ff"
    assert BlockKeys.parse("00000000000000FF") == 255
    for bad in ("ff", "0x000000000000ff", "+000000000000000", "0000_00000000000", 5):
        with pytest.raises(ValueError):
            BlockKeys.parse(bad)


def test_packed_ids_key_exactly_as_a_list():
    """0.19: an ``array('I')`` (a tokenizer lane's ids) is packed once; the keys are the
    same, a partial last block and the 2048-block bound included."""
    import array
    import random

    rng = random.Random("packed-keys")
    for _ in range(200):
        size = rng.choice([1, 4, 16])
        tokens = [rng.randrange(1 << 32) for _ in range(rng.randrange(0, 200))]
        assert BlockKeys.of("m", size, array.array("I", tokens)) == BlockKeys.of("m", size,
                                                                                 tokens)
    long = list(range(16 * 2050))
    assert BlockKeys.of("m", 16, array.array("I", long)) == BlockKeys.of("m", 16, long)
