"""``BlockKeys``: omnia's chained block keys (D25), against an independent reading of the rule in
``kv.proto`` and the key vectors; every test on both implementations (D43), and the Rust one
against the Python oracle over random token arrays."""

from __future__ import annotations

import array
import hashlib
import random
import struct

import pytest

from omnia_infer.inference.engines.kv import BlockKeys
from tests.helpers import KV_IMPLEMENTATIONS, use_kv


@pytest.fixture(autouse=True, params=KV_IMPLEMENTATIONS)
def implementation(request, monkeypatch):
    use_kv(request.param, monkeypatch)
    return request.param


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
    rng = random.Random("packed-keys")
    for _ in range(200):
        size = rng.choice([1, 4, 16])
        tokens = [rng.randrange(1 << 32) for _ in range(rng.randrange(0, 200))]
        assert BlockKeys.of("m", size, array.array("I", tokens)) == BlockKeys.of("m", size,
                                                                                 tokens)
    long = list(range(16 * 2050))
    assert BlockKeys.of("m", 16, array.array("I", long)) == BlockKeys.of("m", 16, long)


def test_keys_travel_packed_and_back():
    tokens = list(range(40))
    data = BlockKeys.packed("m", 8, tokens)
    assert len(data) == 5 * 8 and BlockKeys.unpack(data) == BlockKeys.of("m", 8, tokens)
    assert BlockKeys.packed("m", 8, tokens[:7]) == b"" == BlockKeys.packed("m", 0, tokens)
    assert BlockKeys.packed("m", 2, range(4)) == struct.pack(
        ">2Q", *BlockKeys.of("m", 2, [0, 1, 2, 3]))  # any sequence: the Python path
    with pytest.raises(ValueError):
        BlockKeys.unpack(b"\x00" * 9)


def test_hex_keys_parse_packed_in_one_pass():
    keys = ["00000000000000ff", "0123456789ABCDEF"]
    assert BlockKeys.parse_packed(keys) == struct.pack(">2Q", 255, 0x0123456789ABCDEF)
    assert BlockKeys.parse_packed([]) == b""
    for bad in (["ff"], ["0" * 15, "0" * 17], ["0x00000000000000"], ["00000000 0000000"],
                ["+000000000000000"], ["000000000000000g"], [5], ["0000_00000000000"]):
        with pytest.raises(ValueError):
            BlockKeys.parse_packed(bad)


def test_other_sequences_key_on_the_python_path():
    assert BlockKeys.of("m", 2, range(4)) == BlockKeys.of("m", 2, [0, 1, 2, 3])
    assert BlockKeys.of("m", 2 ** 32, [1, 2]) == ()


def _tokens(rng: random.Random, count: int) -> list:
    """Mostly uint32 ids; now and then one that ends the chain (out of range, negative, a bool,
    a float)."""
    out = []
    for _ in range(count):
        roll = rng.random()
        out.append(rng.randrange(1 << 32) if roll < 0.985 else rng.choice(
            [1 << 32, -1, True, False, 1.0, (1 << 64) + 3]))
    return out


def test_the_native_keys_are_the_oracles(monkeypatch, implementation):
    """10,000 seeded random token arrays over models, block sizes and ids out of range: the
    same keys from the Rust module and from this module's own code, for a list, a tuple and an
    ``array('I')``."""
    if implementation != "native":
        pytest.skip("compares the native module with the oracle")
    from omnia_infer.core.native import NativeKv

    native = NativeKv.load()
    rng = random.Random("native-keys")
    models = ["m", "Qwen/Qwen2.5-0.5B-Instruct", "模型", "a\udcffb"]
    for _ in range(10_000):
        model, size = rng.choice(models), rng.choice([1, 2, 3, 4, 16])
        tokens = _tokens(rng, rng.randrange(0, 120))
        monkeypatch.setattr(NativeKv, "_loaded", None)
        want = BlockKeys.of(model, size, tokens)
        monkeypatch.setattr(NativeKv, "_loaded", native)
        assert BlockKeys.of(model, size, tokens) == want
        assert BlockKeys.of(model, size, tuple(tokens)) == want
        assert BlockKeys.unpack(BlockKeys.packed(model, size, tokens)) == want
        ids = array.array("I", [t % (1 << 32) for t in tokens if type(t) is int])
        monkeypatch.setattr(NativeKv, "_loaded", None)
        want = BlockKeys.of(model, size, ids)
        monkeypatch.setattr(NativeKv, "_loaded", native)
        assert BlockKeys.of(model, size, ids) == want
