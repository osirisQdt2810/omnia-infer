"""The routing decisions are a contract (D21): ``contracts/conformance/routing/v1/requests/``
pins what a request reads as (its chained chunk hashes and its session digest), and
``decisions/`` pins which replica each request goes to and why, step by step, over a table that
may be replaced while the affinity memory persists, and (0.17) over what each replica's engine
says it holds. Any reader must reproduce both bit for bit; this is the Python one's run."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from omnia_infer.core.contracts.admission.refusals import Saturated
from omnia_infer.core.contracts.routing.routes import ROUTING_WIRE, ModelRoutes
from omnia_infer.router import KvBlockIndex, ReplicaCount, RouteChooser, RouteRequest

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "routing" / "v1"
REQUESTS = sorted((VECTORS / "requests").glob("*.json"))
DECISIONS = sorted((VECTORS / "decisions").glob("*.jsonl"))
#: What the decision vectors must cover, between them.
REASONS = {"", "only", "room", "free_slot", "balanced", "tie", "prefix", "session", "load",
           "round_robin", "kv_room"}
#: ``kv.v1``'s media, as a decision vector names them.
MEDIA = {"gpu": 1, "cpu": 2, "disk": 3}


class Meter:
    """A ``RouteMeter`` keeping the reason recorded, and the blocks a precise route predicted
    held (None when it was not precise)."""

    def __init__(self) -> None:
        self.reason = ""
        self.blocks = None

    def routed(self, reason: str) -> None:
        self.reason = reason

    def prefix_chunks(self, matched: int, missed: int) -> None:
        pass

    def prefix_blocks(self, matched: int, missed: int) -> None:
        self.blocks = matched

    def saturated(self, action: str) -> None:
        pass


def _body(vector: dict) -> bytes:
    if "body_base64" in vector:
        body = base64.b64decode(vector["body_base64"])
    else:
        body = vector["body_text"].encode("utf-8", "surrogatepass")
    return body + b" " * (vector.get("pad_to_bytes", len(body)) - len(body))


@pytest.mark.parametrize("path", REQUESTS, ids=lambda p: p.stem)
def test_each_request_reads_as_its_vector(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    request = RouteRequest.of(_body(vector), vector["headers"])
    assert [f"{c:016x}" for c in request.chunks] == vector["chunks"]
    assert request.session == vector["session"]


def _engines(index: KvBlockIndex, kv: dict, known: set) -> None:
    """A step's ``kv``: each run's state as its engine's events left it, replacing what the
    index held of that run (0.17, D25)."""
    for key, state in kv.items():
        known.add(key)
        if not state.get("live", False):
            index.retain(known - {key})
            continue
        index.reset(key, state["block_tokens"])
        for block, medium in state.get("held", []):
            index.stored(key, [int(block, 16)], MEDIA[medium])
        index.speculate(key, [int(block, 16) for block in state.get("speculative", [])])


def _replay(path: Path) -> list[tuple[dict, dict]]:
    """Every step's ``(expected, got)``."""
    chooser = RouteChooser(model="m")
    routes = ModelRoutes()
    known: set = set()
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        step = json.loads(line)
        if "routes" in step:
            routes = ROUTING_WIRE.decode(ModelRoutes, step["routes"])
            continue
        _engines(chooser.memory.kv, step.get("kv", {}), known)
        counts = {c["key"]: ReplicaCount(c["load"], c.get("waiting", 0),
                                         c.get("queue_full", False)) for c in step["counts"]}
        asked = step["request"]
        request = RouteRequest(tuple(int(h, 16) for h in asked["chunks"]), asked["session"],
                               tuple(int(h, 16) for h in asked.get("blocks", [])),
                               asked.get("block_tokens", 0), asked.get("prompt_tokens", 0))
        meter = Meter()
        try:
            key = chooser.choose(routes, counts, request, meter)
            got = {"none": True} if key is None else {"key": key, "reason": meter.reason}
            if meter.blocks is not None:
                got["predicted_blocks"] = meter.blocks
        except Saturated:
            got = {"refused": "saturated"}
        out.append((step["expect"], got))
    return out


@pytest.mark.parametrize("path", DECISIONS, ids=lambda p: p.stem)
def test_each_decision_is_reproduced(path):
    for expected, got in _replay(path):
        assert got == expected


def test_the_vectors_cover_every_reason_and_outcome():
    expects = [expected for path in DECISIONS for expected, _got in _replay(path)]
    assert {e["reason"] for e in expects if "reason" in e} >= REASONS
    assert any("refused" in e for e in expects) and any("none" in e for e in expects)
    assert {p.stem for p in DECISIONS} >= {"saturation_shadow", "saturation_enforce",
                                           "no_profile", "fallback", "draining",
                                           "starting_skipped", "zero_weights",
                                           "margin_tie_written_order", "table_replaced",
                                           "kv_room", "kv_prefix", "kv_overlap",
                                           "kv_partial"}
    assert any("predicted_blocks" in e for e in expects)
