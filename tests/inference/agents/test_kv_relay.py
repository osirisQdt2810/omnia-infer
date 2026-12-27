"""The agent's KV event relay (D25): keying, the stream's resets, the relay's batches, and the
whole path over a real ZMTP connection."""

from __future__ import annotations

import asyncio
import hashlib
import random

import pytest

from omnia_infer.inference.agents.kv_relay import KvKeyer, KvRelay, KvRun, KvStream
from omnia_infer.inference.engines.kv.batches import ClearedBlocks, RemovedBlocks, StoredBlocks
from omnia_infer.inference.engines.kv.events import (
    KV_WIRE,
    BlocksStored,
    KvAck,
    KvEvent,
    Medium,
    ReplicaKvEvents,
)
from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.engines.kv.source import EngineKvEvents
from omnia_infer.inference.engines.kv.unpacker import MsgPacker
from omnia_infer.inference.engines.kv.zmtp import ZmtpPublisher
from tests.helpers import KV_IMPLEMENTATIONS, kv_keys, use_kv

pytestmark = pytest.mark.timeout(30)
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _h(i: int) -> bytes:
    return hashlib.sha256(str(i).encode()).digest()


def _stored(event: KvEvent) -> list[int]:
    return [BlockKeys.parse(k) for k in event.stored.keys]


# --- KvKeyer -----------------------------------------------------------------------------------
@pytest.fixture(params=KV_IMPLEMENTATIONS)
def implementation(request, monkeypatch):
    """The keyer's map in Python or in Rust (D43): KvKeyer's own tests run on both."""
    use_kv(request.param, monkeypatch)
    return request.param


def test_a_chain_split_over_events_keys_as_the_whole_prompt(implementation):
    tokens = list(range(64))
    keyer = KvKeyer(MODEL)
    first, _, _ = keyer.key([StoredBlocks((_h(0), _h(1)), None, tuple(tokens[:32]), 16)])
    second, dropped, size = keyer.key([StoredBlocks((_h(2), _h(3)), _h(1),
                                                    tuple(tokens[32:]), 16)])
    assert _stored(first[0]) + _stored(second[0]) == list(BlockKeys.of(MODEL, 16, tokens))
    assert (dropped, size) == (0, 16)


def test_what_cannot_be_keyed_is_dropped_and_counted(implementation):
    keyer = KvKeyer(MODEL)
    events, dropped, size = keyer.key([
        StoredBlocks((_h(1),), _h(99), tuple(range(16)), 16),          # unknown parent
        StoredBlocks((_h(2),), None, tuple(range(16)), 16, lora=True),  # a LoRA block
        StoredBlocks((_h(3), _h(4)), None, tuple(range(20)), 16),       # not whole blocks
        StoredBlocks((_h(5), _h(6)), None, (1,) * 16 + (2 ** 32,) * 16, 16)])  # a bad id
    assert dropped == 1 + 1 + 2 + 1
    assert len(events) == 1 and len(events[0].stored.keys) == 1 and size == 16


def test_a_removal_maps_known_hashes_and_ignores_the_others(implementation):
    keyer = KvKeyer(MODEL)
    stored, _, _ = keyer.key([StoredBlocks((_h(1),), None, tuple(range(16)), 16)])
    removed, _, _ = keyer.key([RemovedBlocks((_h(1), _h(7)), "cpu"), ClearedBlocks()])
    assert removed[0].removed.keys == stored[0].stored.keys
    assert removed[0].removed.medium is Medium.CPU and removed[1].cleared is not None
    # The map keeps a removed hash: a later block still finds its parent.
    later, dropped, _ = keyer.key([StoredBlocks((_h(2),), _h(1), tuple(range(16, 32)), 16)])
    assert dropped == 0 and _stored(later[0]) == [BlockKeys.of(MODEL, 16, range(32))[1]]


def test_the_map_is_capped_oldest_first(monkeypatch, implementation):
    monkeypatch.setattr(KvKeyer, "capacity", 3)
    keyer = KvKeyer(MODEL)
    keyer.key([StoredBlocks(tuple(_h(i) for i in range(5)), None, tuple(range(80)), 16)])
    assert len(keyer) == 3
    _, dropped, _ = keyer.key([StoredBlocks((_h(10),), _h(0), tuple(range(16)), 16)])
    assert dropped == 1  # its parent aged out


def test_a_long_store_is_split_into_bounded_events(monkeypatch, implementation):
    monkeypatch.setattr(KvKeyer, "keys_per_event", 2)
    events, _, _ = KvKeyer(MODEL).key([StoredBlocks(tuple(_h(i) for i in range(5)), None,
                                                    tuple(range(80)), 16)])
    assert [len(e.stored.keys) for e in events] == [2, 2, 1]


def _engine_hash(rng: random.Random):
    """A small pool of hashes, as engines send them: bytes or ints (some beyond 128 bits)."""
    pick = rng.randrange(12)
    return [_h(pick), pick, -pick, (1 << 130) + pick][pick % 4]


def _engine_events(rng: random.Random) -> list:
    events = []
    for _ in range(rng.randrange(1, 4)):
        roll = rng.random()
        if roll < 0.65:
            count, size = rng.randrange(0, 4), rng.choice([1, 2, 4])
            tokens = [rng.randrange(1000) for _ in range(count * size + (rng.random() < 0.05))]
            if tokens and rng.random() < 0.1:
                tokens[rng.randrange(len(tokens))] = rng.choice([1 << 32, -1, True])
            parent = None if rng.random() < 0.3 else _engine_hash(rng)
            events.append(StoredBlocks(tuple(_engine_hash(rng) for _ in range(count)), parent,
                                       tuple(tokens), size, lora=rng.random() < 0.05,
                                       medium=rng.choice(["gpu", "cpu", "disk", "tape"])))
        elif roll < 0.95:
            events.append(RemovedBlocks(tuple(_engine_hash(rng) for _ in range(
                rng.randrange(4))), rng.choice(["gpu", "cpu"])))
        else:
            events.append(ClearedBlocks())
    return events


def test_the_rust_keyer_keys_and_drops_as_the_oracle(monkeypatch):
    """2,000 seeded random runs of engine events, the map capped low enough to age out: the same
    relayed events, the same drop counts and the same map size from Rust and from Python."""
    kv_keys("rust")  # skipped without the wheel
    monkeypatch.setattr(KvKeyer, "capacity", 6)
    for seed in range(2000):
        monkeypatch.setenv("OMNIA_INFER_KV_KEYS", "python")
        oracle = KvKeyer(MODEL)
        monkeypatch.setenv("OMNIA_INFER_KV_KEYS", "rust")
        keyer = KvKeyer(MODEL)
        rng = random.Random(seed)
        for _ in range(12):
            events = _engine_events(rng)
            assert keyer.key(events) == oracle.key(events), seed
            assert len(keyer) == len(oracle), seed


# --- KvStream ----------------------------------------------------------------------------------
SOURCE = EngineKvEvents("tcp://127.0.0.1:9", "vllm", "", "/tokenize")
RUN = KvRun("r#1", 2, MODEL, SOURCE)


def _message(seq: int, *events) -> list[bytes]:
    return [b"", seq.to_bytes(8, "big"), MsgPacker.pack([0.0, list(events)])]


def _vllm_stored(hashes, parent, tokens):
    return ["BlockStored", list(hashes), parent, list(tokens), 16, None, None, None]


def test_the_first_message_a_gap_and_a_bad_message_reset():
    stream = KvStream(RUN)
    first = stream.read(_message(3, _vllm_stored([_h(1)], None, range(16))))
    assert first.reset and first.key == "r#1/2" and first.block_tokens == 16
    assert not stream.read(_message(4, ["AllBlocksCleared"])).reset
    assert stream.read(_message(6, ["AllBlocksCleared"])).reset  # 5 was lost
    assert stream.read([b"", b"short", b""]) is None
    assert stream.read(_message(7, ["AllBlocksCleared"])).reset
    assert stream.read([b"", (8).to_bytes(8, "big"), b"\xc1"]) is None
    assert stream.read(_message(9, ["AllBlocksCleared"])).reset
    stream.restart()
    assert stream.read(_message(10, ["AllBlocksCleared"])).reset


# --- KvRelay -----------------------------------------------------------------------------------
class Sink:
    def __init__(self) -> None:
        self.batches = []
        self.ack = KvAck()
        self.fail = False

    async def __call__(self, batch):
        if self.fail:
            raise ConnectionError("down")
        self.batches.append(batch)
        return self.ack


def _events(key: str, count: int, *, reset: bool = False) -> ReplicaKvEvents:
    replica, generation = key.split("/")
    return ReplicaKvEvents(replica, int(generation), MODEL, 16, reset, 0, tuple(
        KvEvent(cleared=None, removed=None, stored=None) for _ in range(count)))


async def test_pending_events_merge_per_run_and_a_reset_replaces_them():
    sink = Sink()
    relay = KvRelay(lambda: (), sink, agent_id="a", epoch=lambda: 7)
    relay._take(_events("r#1/1", 2, reset=True))
    relay._take(_events("r#2/1", 1))
    relay._take(_events("r#1/1", 3))
    relay._take(_events("r#2/1", 4, reset=True))
    await relay.flush()
    [batch] = sink.batches
    assert (batch.agent_id, batch.epoch) == ("a", 7)
    assert [(r.key, r.reset, len(r.events)) for r in batch.replicas] == [
        ("r#1/1", True, 5), ("r#2/1", True, 4)]


async def test_batches_split_at_the_event_and_the_byte_bound(monkeypatch):
    monkeypatch.setattr(KvRelay, "max_events", 3)
    relay = KvRelay(lambda: (), Sink())
    batches = relay.batches([_events("r#1/1", 7, reset=True), _events("r#2/1", 1)])
    assert [[(r.key, r.reset, len(r.events)) for r in b.replicas] for b in batches] == [
        [("r#1/1", True, 3)], [("r#1/1", False, 3)], [("r#1/1", False, 1), ("r#2/1", False, 1)]]
    monkeypatch.setattr(KvRelay, "max_events", 4096)
    monkeypatch.setattr(KvRelay, "max_body_bytes", 120)
    assert len(relay.batches([_events("r#1/1", 1), _events("r#2/1", 1),
                              _events("r#3/1", 1)])) == 3
    monkeypatch.setattr(KvRelay, "max_body_bytes", 1 << 20)
    stored = KvEvent(stored=BlocksStored(tuple(f"{i:016x}" for i in range(16_384)), Medium.GPU))
    big = ReplicaKvEvents("r#1", 1, MODEL, 16, False, 0, (stored,) * 4)
    sizes = [len(KV_WIRE.dumps(b)) for b in relay.batches([big])]
    assert len(sizes) >= 2 and max(sizes) <= 1 << 20  # each under the coordinator's cap


async def test_a_failed_or_reregistered_flush_resets_the_streams():
    sink = Sink()
    runs = [RUN]
    relay = KvRelay(lambda: runs, sink)
    relay.follow()
    stream = relay.streams[RUN.key]
    stream.read(_message(0, ["AllBlocksCleared"]))
    relay._take(_events(RUN.key, 1))
    sink.fail = True
    await relay.flush()
    assert [(p.key, p.reset, p.events) for p in relay._pending] == [(RUN.key, True, ())]
    sink.fail = False
    await relay.flush()
    assert sink.batches[-1].replicas[0].reset  # the reset went out before the engine spoke
    sink.batches.clear()
    assert stream.read(_message(1, ["AllBlocksCleared"])).reset
    sink.fail, sink.ack = False, KvAck(reregister=True)
    relay._take(_events(RUN.key, 1))
    await relay.flush()
    assert stream.read(_message(2, ["AllBlocksCleared"])).reset
    await relay.aclose()


async def test_too_much_held_is_dropped_and_every_stream_resets(monkeypatch):
    monkeypatch.setattr(KvRelay, "max_pending", 5)
    relay = KvRelay(lambda: [RUN], Sink())
    relay.follow()
    stream = relay.streams[RUN.key]
    stream.read(_message(0, ["AllBlocksCleared"]))
    relay._take(_events(RUN.key, 6))
    assert relay._pending == [] and stream.read(_message(1, ["AllBlocksCleared"])).reset
    await relay.aclose()


async def test_a_run_that_ends_is_unfollowed_and_a_new_one_followed():
    runs = [RUN]
    relay = KvRelay(lambda: runs, Sink())
    relay.follow()
    assert set(relay.streams) == {"r#1/2"}
    relay._take(_events("r#1/2", 1))
    runs[:] = [KvRun("r#1", 3, MODEL, SOURCE), KvRun("r#2", 1, MODEL, EngineKvEvents())]
    relay.follow()
    assert set(relay.streams) == {"r#1/3"} and relay._pending == []
    await relay.aclose()


async def test_events_cross_a_real_connection_into_batches():
    """The whole agent side: an engine-like publisher dials the run's endpoint, and the relay
    hands keyed batches to its sink."""
    from omnia_infer.core.process.loopback_port import LoopbackPort

    port = LoopbackPort.any_free()
    run = KvRun("r#1", 1, MODEL, EngineKvEvents(f"tcp://127.0.0.1:{port}", "vllm"))
    sink = Sink()
    relay = KvRelay(lambda: [run], sink)
    task = asyncio.ensure_future(relay.run())
    publisher = ZmtpPublisher("127.0.0.1", port)
    publisher.start()
    try:
        await asyncio.wait_for(publisher.subscribed(), 5)
        tokens = list(range(32))
        await publisher.publish(_message(0, _vllm_stored([_h(1), _h(2)], None, tokens)))
        for _ in range(100):
            if sink.batches:
                break
            await asyncio.sleep(0.05)
        [batch] = sink.batches
        [events] = batch.replicas
        assert events.reset and _stored(events.events[0]) == list(
            BlockKeys.of(MODEL, 16, tokens))
    finally:
        await publisher.aclose()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
