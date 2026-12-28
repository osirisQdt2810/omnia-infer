"""The agent protocol's conformance vectors (D16), ``contracts/conformance/agent/v1/``: one
canonical encoding per message (``messages/``), inputs a reader must accept and what they read
as (``tolerant/``), and inputs it must refuse (``invalid/``). Any implementation can replay
them; this is the Python one's run.

``messages/`` are golden files: regenerate them with ``OMNIA_INFER_UPDATE_GOLDEN=1`` and review
the diff (a change there is a change of the wire)."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import pytest

from omnia_infer.core.contracts.agent.messages import (
    DeviceReport,
    LoadOrder,
    ReplicaLoad,
    ReplicaReport,
    ReplicaState,
    SliceReport,
)
from omnia_infer.core.contracts.agent.protocol import (
    AGENT_WIRE,
    AgentEvent,
    Beat,
    Command,
    CommandBatch,
    CommandPoll,
    EventKind,
    Installed,
    InstalledEngine,
    Lease,
    PlaceCommand,
    ReasonCode,
    Registration,
    Report,
    Snapshot,
    UnloadCommand,
)
from omnia_infer.core.contracts.engine.gauges import EngineGauges, EngineLoad
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.contracts.kv.source import EngineKvEvents
from omnia_infer.core.contracts.wire import WireError
from omnia_infer.core.devices import Device, Eligibility, EligibilityCode

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "agent" / "v1"
UPDATE = os.environ.get("OMNIA_INFER_UPDATE_GOLDEN") == "1"

CARD = Device("nvidia", 1, "NVIDIA RTX A5000", 24564, 912, 7, True,
              (("CUDA_VISIBLE_DEVICES", "1"),), owners_known=True, own_apps=1)
ELIGIBLE = Eligibility(True, Eligibility.OURS, EligibilityCode.OURS)
SLICE = SliceReport("nvidia", (DeviceReport(CARD, ELIGIBLE),))
REPLICA = ReplicaReport("qwen3-4b#2", "qwen3-4b", ReplicaState.READY, CARD, 0.25, 41873, 12.5,
                        generation=3, pid=48211)
LOAD = ReplicaLoad("qwen3-4b#2", "qwen3-4b", EngineLoad(2, 0, 0.125))
VLLM = InstalledEngine("vllm", ("gpu",))
INSTALLED = Installed((VLLM, InstalledEngine("llamacpp", ("cpu", "gpu"))),
                      ("qwen3-4b", "whisper-small"))
SNAPSHOT = Snapshot((SLICE,), (REPLICA,), (LOAD,), INSTALLED)
GAUGES = EngineGauges.prometheus(running=("vllm:num_requests_running",),
                                 waiting=("vllm:num_requests_waiting",),
                                 kv_usage=("vllm:kv_cache_usage_perc",))
LAUNCH = WorkerLaunch(("vllm", "serve", "/models/qwen3-4b", "--port", "41873", "--api-key",
                       "s3cret"), {"HF_HUB_OFFLINE": "1"}, "/health", 900.0, ("/opt/cuda/lib",),
                      20480, GAUGES)
KV_EVENTS = EngineKvEvents("tcp://127.0.0.1:41874", "vllm", "", "/tokenize")
ORDER = LoadOrder("qwen3-4b#2", CARD, 0.25, model="qwen3-4b", generation=3, port=41873)

#: One canonical instance of each message: what ``messages/<Message>.json`` encodes.
CANONICAL = {
    "Device": CARD,
    "Eligibility": ELIGIBLE,
    "DeviceReport": DeviceReport(CARD, ELIGIBLE),
    "SliceReport": SLICE,
    "ReplicaReport": REPLICA,
    "EngineLoad": EngineLoad(2, 0, 0.125),
    "ReplicaLoad": LOAD,
    "Snapshot": SNAPSHOT,
    "InstalledEngine": VLLM,
    "Installed": INSTALLED,
    "Registration": Registration("gpu-b", "0.14.0", 48100, SNAPSHOT,
                                 "https://gpu-b.example:8724", "linux/cuda"),
    "Lease": Lease(1073741829, 5.0, 1.0, 2.0, "a-data-token-for-this-epoch"),
    "AgentEvent": AgentEvent(EventKind.FAILED, "qwen3-4b#2", 3,
                             reason_code=ReasonCode.INSUFFICIENT_MEMORY,
                             detail="nvidia:1 has 18000 MiB free; qwen3-4b holds 20480 MiB"),
    "Report": Report("nvidia-1", 4, (AgentEvent(EventKind.SPAWNED, "qwen3-4b#2", 3, 48211),
                                     AgentEvent(EventKind.READY, "qwen3-4b#2", 3)), SNAPSHOT),
    "Beat": Beat(reregister=True),
    "EngineGauges": GAUGES,
    "EngineKvEvents": KV_EVENTS,
    "WorkerLaunch": LAUNCH,
    "LoadOrder": ORDER,
    "PlaceCommand": PlaceCommand(ORDER, LAUNCH),
    "UnloadCommand": UnloadCommand("qwen3-4b#2", 3, "idle for 15.0 min"),
    "Command": Command(7, unload=UnloadCommand("qwen3-4b#2", 3, "making room")),
    "CommandPoll": CommandPoll("nvidia-1", 4, 6),
    "CommandBatch": CommandBatch((Command(7, place=PlaceCommand(ORDER, LAUNCH)),
                                  Command(8, unload=UnloadCommand("qwen3-4b#2", 2)))),
}


def _text(data) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def _vectors(folder: str) -> list[Path]:
    return sorted((VECTORS / folder).glob("*.json"))


def test_every_message_has_a_canonical_instance():
    assert set(CANONICAL) == set(AGENT_WIRE.schema.messages)
    assert {type(v) for v in CANONICAL.values()} == set(AGENT_WIRE.schema.messages.values())


@pytest.mark.parametrize("name", sorted(CANONICAL))
def test_each_message_encodes_to_its_golden_file(name):
    path = VECTORS / "messages" / f"{name}.json"
    encoded = _text(AGENT_WIRE.encode(CANONICAL[name]))
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == encoded


@pytest.mark.parametrize("name", sorted(CANONICAL))
def test_each_golden_file_decodes_to_its_instance(name):
    data = json.loads((VECTORS / "messages" / f"{name}.json").read_text(encoding="utf-8"))
    assert AGENT_WIRE.decode(AGENT_WIRE.schema.messages[name], data) == CANONICAL[name]


def test_there_are_tolerant_and_invalid_vectors():
    assert len(_vectors("tolerant")) >= 6 and len(_vectors("invalid")) >= 6


@pytest.mark.parametrize("path", _vectors("tolerant"), ids=lambda p: p.stem)
def test_each_tolerant_input_reads_as_expected(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    message = AGENT_WIRE.schema.messages[vector["message"]]
    read = AGENT_WIRE.decode(message, vector["input"])
    AGENT_WIRE.validate(read)
    assert AGENT_WIRE.encode(read) == vector["expected"]


@pytest.mark.parametrize("path", _vectors("invalid"), ids=lambda p: p.stem)
def test_each_invalid_input_is_refused(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    message = AGENT_WIRE.schema.messages[vector["message"]]
    with pytest.raises(WireError):
        AGENT_WIRE.validate(AGENT_WIRE.decode(message, vector["input"]))


def test_kv_events_have_their_own_golden_and_leave_the_others_unchanged():
    """0.17 (D25): ``WorkerLaunch.kv_events`` and ``host_mib`` travel in a place command;
    absent (every golden above) they are not written, so every older golden reads the same."""
    launch = dataclasses.replace(LAUNCH, kv_events=KV_EVENTS, host_mib=4096)
    path = VECTORS / "messages" / "WorkerLaunch.kv_events.json"
    encoded = _text(AGENT_WIRE.encode(launch))
    if UPDATE:
        path.write_text(encoded, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == encoded
    assert AGENT_WIRE.decode(WorkerLaunch, json.loads(encoded)) == launch
    assert "kv_events" not in AGENT_WIRE.encode(LAUNCH)
    nested = CommandBatch((Command(1, place=PlaceCommand(ORDER, launch)),))
    read = AGENT_WIRE.decode(CommandBatch, json.loads(_text(AGENT_WIRE.encode(nested))))
    assert read == nested and read.commands[0].place.launch.kv_events == KV_EVENTS
    assert read.commands[0].place.launch.host_mib == 4096


def test_a_draining_snapshot_has_its_own_golden_and_leaves_the_others_unchanged():
    """1.0 (D37): ``Snapshot.draining`` (field 5) travels in a report and a registration;
    false (every golden above) it is not written, so every older golden reads the same."""
    draining = dataclasses.replace(SNAPSHOT, draining=True)
    path = VECTORS / "messages" / "Snapshot.draining.json"
    encoded = _text(AGENT_WIRE.encode(draining))
    if UPDATE:
        path.write_text(encoded, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == encoded
    assert AGENT_WIRE.decode(Snapshot, json.loads(encoded)) == draining
    assert "draining" not in AGENT_WIRE.encode(SNAPSHOT)
    report = Report("node-b", 7, (), draining)
    assert AGENT_WIRE.decode(Report, AGENT_WIRE.encode(report)) == report
