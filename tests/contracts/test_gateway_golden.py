"""The gateway channel's conformance vectors (D16, D30), ``contracts/conformance/gateway/v1/``:
one canonical encoding per message (``messages/``), inputs a reader must accept and what they
read as (``tolerant/``), and inputs it must refuse (``invalid/``).

``messages/`` are golden files: regenerate them with ``OMNIA_INFER_UPDATE_GOLDEN=1`` and review
the diff (a change there is a change of the wire)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from omnia_infer.core.contracts.admission.grant import Outcome
from omnia_infer.core.contracts.admission.refusals import RefusalReason
from omnia_infer.core.contracts.gateway.messages import (
    GATEWAY_WIRE,
    Admit,
    Admitted,
    Bye,
    Cancel,
    Drain,
    Ensure,
    Ensured,
    Failure,
    FlowTerms,
    Frame,
    Hello,
    MetricsPull,
    MetricsSnapshot,
    Ping,
    Pong,
    PromptInput,
    Ready,
    Refused,
    Release,
    Resolve,
    Resolved,
    StreamEnded,
    Welcome,
)
from omnia_infer.core.contracts.routing.digest import RouteDigest
from omnia_infer.core.contracts.wire import WireError
from omnia_infer.core.telemetry.merge import Label, MetricFamily, MetricSample
from omnia_infer.router.request import RouteRequest

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "gateway" / "v1"
UPDATE = os.environ.get("OMNIA_INFER_UPDATE_GOLDEN") == "1"

DIGEST = RouteDigest(("8a1f00c3d2e4b5a6", "00000000000000ff"), "5d41402abc4b2a76",
                     ("0123456789abcdef",), 16, 1200)
FLOW = FlowTerms("team-a", 2.0, 1)
FAILURE = Failure("model_not_offered", "'qwen3-4b' is not offered on this server for gpu", 404,
                  (Label("model", "qwen3-4b"), Label("mode", "gpu"), Label("filter", "llama*")))
SAMPLE = MetricSample("omnia_infer_requests_total",
                      (Label("route", "/v1/chat/completions"), Label("status", "200")), 12.0)
FAMILY = MetricFamily("omnia_infer_requests_total", "Requests answered.", "counter", (SAMPLE,))
ADMITTED = Admitted(7, 41, "qwen3-4b#1/3", "https://gpu-b.example:8724", True,
                    {"Authorization": "Bearer data-token", "X-Omnia-Replica": "qwen3-4b#1/3"},
                    512, True, 0.25)

#: One canonical instance of each message: what ``messages/<Message>.json`` encodes.
PROMPT = PromptInput("/v1/chat/completions",
                     '{"messages": [{"role": "user", "content": "Hello, café ☕"}]}')

CANONICAL = {
    "RouteDigest": DIGEST,
    "FlowTerms": FLOW,
    "Admit": Admit(7, "qwen3-4b", "gpu", "req-1", DIGEST, FLOW, 120.0),
    "PromptInput": PROMPT,
    "Admitted": ADMITTED,
    "Refused": Refused(8, RefusalReason.INSUFFICIENT_MEMORY, "nvidia:0 has 3000 MiB free", 120,
                       "insufficient_memory"),
    "Release": Release(41, Outcome.STREAMING),
    "StreamEnded": StreamEnded(41),
    "Cancel": Cancel(9),
    "Resolve": Resolve(10, "text", "qwen3-4b", "gpu"),
    "Label": Label("model", "qwen3-4b"),
    "Failure": Failure("queue_full", "the queue is full; try again shortly", 503, (), 5),
    "Resolved": Resolved(10, "qwen3-4b", "gpu", FAILURE),
    "Ensure": Ensure(11, "qwen3-4b", "gpu"),
    "Ensured": Ensured(11, Failure("", "the supervisor failed", 500)),
    "Hello": Hello("gw-1", 4242, "0.18.0", 1, "run-secret"),
    "Welcome": Welcome(536870917, True, "-----BEGIN CERTIFICATE-----\n",
                       "http://127.0.0.1:41001", "http://127.0.0.1:41002", "AQID"),
    "Ready": Ready(),
    "MetricsPull": MetricsPull(12),
    "MetricSample": SAMPLE,
    "MetricFamily": FAMILY,
    "MetricsSnapshot": MetricsSnapshot(12, (FAMILY,)),
    "Drain": Drain(),
    "Bye": Bye(2),
    "Ping": Ping(13),
    "Pong": Pong(13),
    "Frame": Frame.of(ADMITTED),
}


def _text(data) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def _vectors(folder: str) -> list[Path]:
    return sorted((VECTORS / folder).glob("*.json"))


def test_every_message_has_a_canonical_instance():
    assert set(CANONICAL) == set(GATEWAY_WIRE.schema.messages)
    assert {type(v) for v in CANONICAL.values()} == set(GATEWAY_WIRE.schema.messages.values())


@pytest.mark.parametrize("name", sorted(CANONICAL))
def test_each_message_encodes_to_its_golden_file(name):
    path = VECTORS / "messages" / f"{name}.json"
    encoded = _text(GATEWAY_WIRE.encode(CANONICAL[name]))
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == encoded


@pytest.mark.parametrize("name", sorted(CANONICAL))
def test_each_golden_file_decodes_to_its_instance(name):
    data = json.loads((VECTORS / "messages" / f"{name}.json").read_text(encoding="utf-8"))
    assert GATEWAY_WIRE.decode(GATEWAY_WIRE.schema.messages[name], data) == CANONICAL[name]


@pytest.mark.parametrize("message", [m for m in CANONICAL.values() if type(m) in Frame.MEMBERS],
                         ids=lambda m: type(m).__name__)
def test_every_member_travels_in_a_frame_and_back(message):
    frame = Frame.of(message)
    assert frame.body == message and Frame.loads(frame.dumps()).body == message


def test_a_digest_carries_its_route_request_exactly():
    request = RouteRequest.of_digest(DIGEST)
    assert request.chunks == (0x8a1f00c3d2e4b5a6, 0xff) and request.blocks == (0x0123456789abcdef,)
    assert request.digest() == DIGEST
    assert FLOW.flow().tenant == "team-a" and type(FLOW).of(FLOW.flow()) == FLOW


def test_there_are_tolerant_and_invalid_vectors():
    assert len(_vectors("tolerant")) >= 5 and len(_vectors("invalid")) >= 5


@pytest.mark.parametrize("path", _vectors("tolerant"), ids=lambda p: p.stem)
def test_each_tolerant_input_reads_as_expected(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    read = GATEWAY_WIRE.decode(GATEWAY_WIRE.schema.messages[vector["message"]], vector["input"])
    assert GATEWAY_WIRE.encode(read) == vector["expected"]


@pytest.mark.parametrize("path", _vectors("invalid"), ids=lambda p: p.stem)
def test_each_invalid_input_is_refused(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(WireError):
        GATEWAY_WIRE.decode(GATEWAY_WIRE.schema.messages[vector["message"]], vector["input"])


def test_an_admit_with_its_prompt_has_its_own_golden_and_leaves_the_others_unchanged():
    """0.19 (D31): ``Admit.prompt`` (field 8) carries the request to key; absent (every golden
    above), nothing is written, so every older golden still reads the same."""
    admit = Admit(7, "qwen3-4b", "gpu", "req-1", DIGEST, FLOW, 0.0, PROMPT)
    path = VECTORS / "messages" / "Admit.prompt.json"
    encoded = _text(GATEWAY_WIRE.encode(admit))
    if UPDATE:
        path.write_text(encoded, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == encoded
    assert GATEWAY_WIRE.decode(Admit, json.loads(encoded)) == admit
    assert "prompt" not in GATEWAY_WIRE.encode(CANONICAL["Admit"])
    assert Frame.loads(Frame.of(admit).dumps()).admit == admit
