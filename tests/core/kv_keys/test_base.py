"""``KvKeys``: the contract every implementation fills (D43). The ABC is abstract; each
implementation keys, indexes and maps engine hashes the same, through the same surface."""

from __future__ import annotations

import array

import pytest

from omnia_infer.core.kv_keys import KeyChain, KvKeys, PackedKeys
from tests.helpers import KV_IMPLEMENTATIONS, kv_keys


@pytest.fixture(params=KV_IMPLEMENTATIONS)
def keys(request) -> KvKeys:
    return kv_keys(request.param)


def test_the_contract_is_abstract():
    with pytest.raises(TypeError):
        KvKeys()  # type: ignore[abstract]


def test_each_keys_a_prompt_as_the_chain(keys):
    tokens = list(range(10))
    want = (KeyChain.chain(KeyChain.seed("m", 4), tokens[:4]),)
    want += (KeyChain.chain(want[0], tokens[4:8]),)
    assert keys.keys_of("m", 4, tokens, 2048) == want
    assert keys.keys_of("m", 4, array.array("I", tokens), 1) == want[:1]
    assert keys.keys_of("m", 4, range(10), 2048) == want  # any sequence
    assert keys.keys_of("m", 0, tokens, 2048) == () == keys.keys_of("m", 2 ** 32, tokens, 9)
    assert PackedKeys.of(keys.packed_of("m", 4, tokens, 2048)) == want
    assert keys.packed_of("m", 0, tokens, 2048) == b""
    assert keys.name in ("python", "rust")


def test_each_index_takes_the_time_from_its_caller(keys):
    index = keys.index(8, 4, 10.0)
    index.reset("r/1", 16)
    index.speculate("r/1", [1, 2], 0.0)
    assert index.run("r/1", [1, 2], 9.9) == (2, 2.0) and index.run("r/1", [1], 10.0) == (0, 0.0)
    index.stored("r/1", PackedKeys.of(bytes(7) + b"\x03").packed, 2, 16)
    assert index.run("r/1", [3], 0.0) == (1, 0.5) and len(index) == 1
    assert index.snapshot("r/1")[2:] == (True, 16) and index.snapshot("x") is None
    assert index.size_of("r/1") == 16 and index.size_of("x") == 0 and index.stream("r/1") == 16
    index.retain([])
    assert not index.any_live() and not index.live(["r/1"])


def test_each_engine_keyer_maps_and_drops_alike(keys):
    keyer = keys.engine_keyer("m", 2)
    stored, dropped = keyer.stored([b"a", 7], None, (1, 2, 3, 4), 2)
    assert dropped == 0 and stored == [f"{k:016x}" for k in KeyChain.of("m", 2, [1, 2, 3, 4],
                                                                        2048)]
    assert keyer.stored([b"b"], b"zz", (5, 6), 2) == ([], 1)  # an unknown parent
    assert keyer.stored([b"c", b"d"], 7, (5, 2 ** 32, 1, 2), 2) == ([], 2)  # a bad id
    assert keyer.stored([b"e"], 7, (1.5, 2), 2) == ([], 1)  # not an int
    assert keyer.stored([], None, (), 2) == ([], 0)
    assert keyer.removed([7, b"a", b"nope"]) == [stored[1], stored[0]] and len(keyer) == 2
