"""The engine gauge vectors (D12, D16), ``contracts/conformance/engine/v1/gauges/``: what an
agent must read from an engine's own load figures (its ``EngineGauges``, as the agent protocol
writes it), and the ``EngineLoad`` it reads as. Unknown stays absent, never 0."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnia_infer.core.contracts.agent.protocol import AGENT_WIRE
from omnia_infer.core.contracts.engine.gauges import EngineGauges

VECTORS = (Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "engine" / "v1"
           / "gauges")
PATHS = sorted(VECTORS.glob("*.json"))


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.stem)
def test_each_body_reads_as_expected(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    gauges = AGENT_WIRE.decode(EngineGauges, vector["gauges"])
    assert AGENT_WIRE.encode(gauges.read(vector["body"].encode("utf-8"))) == vector["expected"]


def test_the_vectors_cover_both_formats_and_the_unreadable():
    stems = {p.stem for p in PATHS}
    assert {"vllm", "sglang_names", "llamacpp_slots", "slots_not_a_list", "empty_body",
            "unknown_format", "nan_skipped", "labels_and_timestamp"} <= stems
