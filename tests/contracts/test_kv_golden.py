"""The KV events' conformance vectors (D16, D25), ``contracts/conformance/kv/v1/``: one canonical
encoding per message (``messages/``), inputs a reader must accept and what they read as
(``tolerant/``), and inputs it must refuse (``invalid/``).

``messages/`` are golden files: regenerate them with ``OMNIA_INFER_UPDATE_GOLDEN=1`` and review
the diff (a change there is a change of the wire)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from omnia_infer.core.contracts.kv.events import (
    KV_WIRE,
    AllCleared,
    BlocksRemoved,
    BlocksStored,
    KvAck,
    KvEvent,
    KvEventBatch,
    Medium,
    ReplicaKvEvents,
)
from omnia_infer.core.contracts.wire import WireError

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "kv" / "v1"
UPDATE = os.environ.get("OMNIA_INFER_UPDATE_GOLDEN") == "1"

STORED = BlocksStored(("5f0e3c1a9b7d2e44", "a1b2c3d4e5f60718"), Medium.GPU)
REMOVED = BlocksRemoved(("0123456789abcdef",), Medium.CPU)
RUN = ReplicaKvEvents("qwen3-4b#2", 3, "qwen3-4b", 16, True, 2,
                      (KvEvent(stored=STORED), KvEvent(removed=REMOVED),
                       KvEvent(cleared=AllCleared())))

#: One canonical instance of each message: what ``messages/<Message>.json`` encodes.
CANONICAL = {
    "BlocksStored": STORED,
    "BlocksRemoved": REMOVED,
    "AllCleared": AllCleared(),
    "KvEvent": KvEvent(stored=STORED),
    "ReplicaKvEvents": RUN,
    "KvEventBatch": KvEventBatch("nvidia-1", 1073741829, (RUN, ReplicaKvEvents("m#1", 1))),
    "KvAck": KvAck(reregister=True),
}


def _text(data) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def _vectors(folder: str) -> list[Path]:
    return sorted((VECTORS / folder).glob("*.json"))


def test_every_message_has_a_canonical_instance():
    assert set(CANONICAL) == set(KV_WIRE.schema.messages)
    assert {type(v) for v in CANONICAL.values()} == set(KV_WIRE.schema.messages.values())


@pytest.mark.parametrize("name", sorted(CANONICAL))
def test_each_message_encodes_to_its_golden_file(name):
    path = VECTORS / "messages" / f"{name}.json"
    encoded = _text(KV_WIRE.encode(CANONICAL[name]))
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == encoded


@pytest.mark.parametrize("name", sorted(CANONICAL))
def test_each_golden_file_decodes_to_its_instance(name):
    data = json.loads((VECTORS / "messages" / f"{name}.json").read_text(encoding="utf-8"))
    assert KV_WIRE.decode(KV_WIRE.schema.messages[name], data) == CANONICAL[name]


def test_a_cleared_event_is_written_as_an_empty_object():
    """``AllCleared`` has no field: its presence in the oneof is the whole event."""
    assert KV_WIRE.encode(KvEvent(cleared=AllCleared())) == {"cleared": {}}
    assert KV_WIRE.decode(KvEvent, {"cleared": {}}) == KvEvent(cleared=AllCleared())


def test_a_run_is_keyed_as_the_router_keys_it():
    assert RUN.key == "qwen3-4b#2/3"


def test_there_are_tolerant_and_invalid_vectors():
    assert len(_vectors("tolerant")) >= 5 and len(_vectors("invalid")) >= 4


@pytest.mark.parametrize("path", _vectors("tolerant"), ids=lambda p: p.stem)
def test_each_tolerant_input_reads_as_expected(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    read = KV_WIRE.decode(KV_WIRE.schema.messages[vector["message"]], vector["input"])
    assert KV_WIRE.encode(read) == vector["expected"]


@pytest.mark.parametrize("path", _vectors("invalid"), ids=lambda p: p.stem)
def test_each_invalid_input_is_refused(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(WireError):
        KV_WIRE.decode(KV_WIRE.schema.messages[vector["message"]], vector["input"])
