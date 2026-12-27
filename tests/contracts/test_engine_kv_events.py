"""The engine KV event vectors (D16, D25), ``contracts/conformance/engine/v1/kv_events/``: an
engine's own stream (each message's sequence number and payload, as the engine sent them) and
the ``omnia.kv.v1`` events an agent relays for each, keyed by omnia's block keys. Replayed
through the agent's own stream reader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnia_infer.inference.agents.kv_relay import KvRun, KvStream
from omnia_infer.inference.engines.kv.events import KV_WIRE
from omnia_infer.inference.engines.kv.source import EngineKvEvents

VECTORS = (Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "engine" / "v1"
           / "kv_events")
STREAMS = sorted(VECTORS.glob("*/*.jsonl"))


@pytest.mark.parametrize("path", STREAMS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_each_stream_relays_as_expected(path):
    head, *messages = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    source = EngineKvEvents("tcp://127.0.0.1:9", head["format"], head["topic"])
    stream = KvStream(KvRun(head["replica_id"], head["generation"], head["model"], source))
    for message in messages:
        frames = [head["topic"].encode(), message["seq"].to_bytes(8, "big"),
                  bytes.fromhex(message["payload_hex"])]
        relayed = stream.read(frames)
        got = None if relayed is None else KV_WIRE.encode(relayed)
        assert got == message["expect"], message["seq"]


def test_the_vectors_cover_the_stream_rules():
    names = {p.stem for p in STREAMS}
    assert {"store_then_extend", "unknown_parent_dropped", "gap_resets", "malformed_resets",
            "int_hashes", "live_capture"} <= names
