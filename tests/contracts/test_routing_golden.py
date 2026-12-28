"""The route table's conformance vectors (D16, D20), ``contracts/conformance/routing/v1/``: one
canonical encoding per message (``messages/``), inputs a reader must accept and what they read
as (``tolerant/``), and inputs it must refuse (``invalid/``).

``messages/`` are golden files: regenerate them with ``OMNIA_INFER_UPDATE_GOLDEN=1`` and review
the diff (a change there is a change of the wire)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from omnia_infer.core.contracts.routing.routes import (
    ROUTING_WIRE,
    AdmissionLimits,
    ModelRoutes,
    ReplicaGauges,
    RouteProfile,
    RouteReplica,
    RouteState,
    RouteTableSnapshot,
    ScorerWeight,
    WatchRequest,
)
from omnia_infer.core.contracts.wire import WireError
from omnia_infer.core.home.tables import RoutingSettings

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "routing" / "v1"
UPDATE = os.environ.get("OMNIA_INFER_UPDATE_GOLDEN") == "1"

GAUGES = ReplicaGauges(requests_running=2, requests_waiting=0, kv_usage=0.125)
PROFILE = RouteProfile.of(RoutingSettings())
LIMITS = AdmissionLimits(4, 16, 30.0, 300.0)
READY = RouteReplica("qwen3-4b#1/3", RouteState.READY, "gpu-b", "nvidia:1", "nvidia",
                     "https://gpu-b.example:8724", True, GAUGES)
STARTING = RouteReplica("qwen3-4b#2/1", RouteState.STARTING, "local", "nvidia:0", "nvidia",
                        "http://127.0.0.1:41873", kv_block_tokens=16, tokenize_path="/tokenize")
ROUTES = ModelRoutes("qwen3-4b", "gpu", "text", "vllm", 2, PROFILE, LIMITS, False,
                     (READY, STARTING))

#: One canonical instance of each message: what ``messages/<Message>.json`` encodes.
CANONICAL = {
    "WatchRequest": WatchRequest(1073741829, 12, 30.0, "reader-1"),
    "RouteTableSnapshot": RouteTableSnapshot(1073741829, 13, (
        ModelRoutes("whisper-small", "cpu", "stt", "whisper", 1, None,
                    AdmissionLimits(1, 16, 30.0, 300.0), True),
        ROUTES)),
    "ScorerWeight": ScorerWeight("prefix", 2.0),
    "RouteProfile": PROFILE,
    "AdmissionLimits": LIMITS,
    "ReplicaGauges": GAUGES,
    "RouteReplica": READY,
    "ModelRoutes": ROUTES,
}


def _text(data) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def _vectors(folder: str) -> list[Path]:
    return sorted((VECTORS / folder).glob("*.json"))


def test_every_message_has_a_canonical_instance():
    assert set(CANONICAL) == set(ROUTING_WIRE.schema.messages)
    assert {type(v) for v in CANONICAL.values()} == set(ROUTING_WIRE.schema.messages.values())


@pytest.mark.parametrize("name", sorted(CANONICAL))
def test_each_message_encodes_to_its_golden_file(name):
    path = VECTORS / "messages" / f"{name}.json"
    encoded = _text(ROUTING_WIRE.encode(CANONICAL[name]))
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == encoded


@pytest.mark.parametrize("name", sorted(CANONICAL))
def test_each_golden_file_decodes_to_its_instance(name):
    data = json.loads((VECTORS / "messages" / f"{name}.json").read_text(encoding="utf-8"))
    assert ROUTING_WIRE.decode(ROUTING_WIRE.schema.messages[name], data) == CANONICAL[name]


def test_there_are_tolerant_and_invalid_vectors():
    assert len(_vectors("tolerant")) >= 5 and len(_vectors("invalid")) >= 4


@pytest.mark.parametrize("path", _vectors("tolerant"), ids=lambda p: p.stem)
def test_each_tolerant_input_reads_as_expected(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    read = ROUTING_WIRE.decode(ROUTING_WIRE.schema.messages[vector["message"]], vector["input"])
    assert ROUTING_WIRE.encode(read) == vector["expected"]


@pytest.mark.parametrize("path", _vectors("invalid"), ids=lambda p: p.stem)
def test_each_invalid_input_is_refused(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(WireError):
        ROUTING_WIRE.decode(ROUTING_WIRE.schema.messages[vector["message"]], vector["input"])


def test_fair_queuing_has_its_own_golden_and_leaves_the_others_unchanged():
    """0.16 (D20, D23): ``AdmissionLimits.fair_queuing`` travels in the table; false (every
    golden above) is not written, so every older golden still reads the same."""
    fair = AdmissionLimits(4, 16, 30.0, 300.0, True)
    path = VECTORS / "messages" / "AdmissionLimits.fair_queuing.json"
    encoded = _text(ROUTING_WIRE.encode(fair))
    if UPDATE:
        path.write_text(encoded, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == encoded
    assert ROUTING_WIRE.decode(AdmissionLimits, json.loads(encoded)) == fair
    assert "fair_queuing" not in ROUTING_WIRE.encode(LIMITS)


def test_overlap_credit_has_its_own_golden_and_leaves_the_others_unchanged():
    """0.19 (D34): ``RouteProfile.overlap_credit`` travels in the table; the default (1, written
    as 0) is not written, so every older golden still reads the same."""
    half = RouteProfile.of(RoutingSettings(overlap_credit=0.5))
    path = VECTORS / "messages" / "RouteProfile.overlap_credit.json"
    encoded = _text(ROUTING_WIRE.encode(half))
    if UPDATE:
        path.write_text(encoded, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == encoded
    assert ROUTING_WIRE.decode(RouteProfile, json.loads(encoded)) == half
    assert "overlap_credit" not in ROUTING_WIRE.encode(PROFILE)
