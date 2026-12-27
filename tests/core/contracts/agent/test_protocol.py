"""The agent protocol's messages (v1): each survives ``Codec`` and JSON (D10) and its own proto3
JSON wire, holds only plain values, and travels its enums as proto value names."""

from __future__ import annotations

import collections.abc
import dataclasses
import enum
import json
import types
import typing

import pytest

from omnia_infer.client.codec import Codec
from omnia_infer.core.contracts.agent import messages, protocol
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
    AgentPaths,
    Beat,
    Command,
    CommandBatch,
    CommandPoll,
    EventKind,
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
from omnia_infer.core.devices import Device, EligibilityCode
from omnia_infer.engines.text.backends.vllm.engine import VllmEngine

CARD = Device(backend="nvidia", index=1, name="A5000", memory_total_mib=24564,
              memory_used_mib=900, utilization_pct=12, has_compute_apps=True,
              env=(("CUDA_VISIBLE_DEVICES", "1"),), owners_known=True, own_apps=1)
LAUNCH = WorkerLaunch(argv=("vllm", "serve", "m", "--api-key", "s3cret"),
                      env={"HF_HOME": "/models", "VLLM_X": "1"}, library_dirs=("/lib",),
                      device_mib=20000, gauges=VllmEngine.gauges)
ORDER = LoadOrder("qwen#1", CARD, 0.25, model="qwen", generation=3, port=41000)
SNAPSHOT = Snapshot(
    slices=(SliceReport("nvidia", (DeviceReport(CARD, CARD.eligibility(True)),)),),
    replicas=(ReplicaReport("qwen#1", "qwen", ReplicaState.READY, CARD, 0.25, 41000, 2.5,
                            generation=3, pid=4242),),
    loads=(ReplicaLoad("qwen#1", "qwen", EngineLoad(2, 0, 0.5)),))

EXAMPLES = [
    SNAPSHOT,
    Snapshot(),
    Registration("nvidia-1", "0.13.0", 999, SNAPSHOT),
    Lease(7, 5.0, 1.0, 2.0),
    AgentEvent(EventKind.SPAWNED, "qwen#1", 3, pid=4242),
    AgentEvent(EventKind.FAILED, "qwen#1", 3, reason_code=ReasonCode.INSUFFICIENT_MEMORY,
               detail="short of 2000 MiB"),
    Report("nvidia-1", 7, (AgentEvent(EventKind.READY, "qwen#1", 3),), SNAPSHOT),
    Report("nvidia-1", 7),
    Beat(),
    Beat(reregister=True),
    Command(1, place=PlaceCommand(ORDER, LAUNCH)),
    Command(2, unload=UnloadCommand("qwen#1", 3, "idle")),
    CommandPoll("nvidia-1", 7, 2),
    CommandBatch((Command(1, place=PlaceCommand(ORDER, LAUNCH)),
                  Command(2, unload=UnloadCommand("qwen#1", 3, "idle")))),
    CommandBatch(reregister=True),
]


@pytest.mark.parametrize("message", EXAMPLES, ids=lambda m: type(m).__name__)
def test_each_message_survives_codec_and_json(message):
    wire = json.loads(json.dumps(Codec.encode(message)))
    assert Codec.decode(type(message), wire) == message


@pytest.mark.parametrize("message", EXAMPLES, ids=lambda m: type(m).__name__)
def test_each_message_survives_its_own_wire(message):
    body = AGENT_WIRE.dumps(message)
    assert AGENT_WIRE.loads(type(message), body) == message


def test_a_place_carries_the_launch_whole():
    [command] = AGENT_WIRE.loads(CommandBatch, AGENT_WIRE.dumps(
        CommandBatch((Command(1, place=PlaceCommand(ORDER, LAUNCH)),)))).commands
    assert command.kind == "place"
    assert command.place.launch == LAUNCH and command.place.order == ORDER
    assert command.place.launch.gauges.read(b"vllm:num_requests_running 2\n").requests_running == 2


def test_enums_travel_as_proto_value_names():
    wire = AGENT_WIRE.encode(Report("a", 1, (AgentEvent(
        EventKind.FAILED, "m#1", 1, reason_code=ReasonCode.IN_USE_BY_ANOTHER_USER),), SNAPSHOT))
    assert wire["events"][0]["kind"] == "EVENT_KIND_FAILED"
    assert wire["events"][0]["reason_code"] == "REASON_CODE_IN_USE_BY_ANOTHER_USER"
    assert wire["snapshot"]["replicas"][0]["state"] == "REPLICA_STATE_READY"
    eligibility = wire["snapshot"]["slices"][0]["devices"][0]["eligibility"]
    assert eligibility == {"eligible": True, "code": "ELIGIBILITY_CODE_OURS",
                           "detail": CARD.eligibility(True).reason}
    assert AGENT_WIRE.encode(VllmEngine.gauges)["format"] == "GAUGE_FORMAT_PROMETHEUS"


def test_units_are_in_the_names():
    assert "offload_fraction" in AGENT_WIRE.encode(ORDER)
    assert "kv_usage_fraction" in AGENT_WIRE.encode(EngineLoad(kv_usage=0.5))
    assert AGENT_WIRE.encode(CARD)["env"] == {"CUDA_VISIBLE_DEVICES": "1"}


def test_the_command_kind_is_its_member():
    assert Command(1, place=PlaceCommand()).kind == "place"
    assert Command(1, unload=UnloadCommand()).kind == "unload"
    assert Command(1).kind == ""


def test_the_paths_carry_the_version():
    assert AgentPaths.REGISTER == "/omnia.agent.v1.AgentControl/Register"
    assert AgentPaths.REPORT == "/omnia.agent.v1.AgentControl/Report"
    assert AgentPaths.POLL_COMMANDS == "/omnia.agent.v1.AgentControl/PollCommands"


def test_every_message_is_in_the_wire_schema():
    classes = set(AGENT_WIRE.schema.messages.values())
    for name in dir(protocol):
        value = getattr(protocol, name)
        if dataclasses.is_dataclass(value) and value.__module__ == protocol.__name__:
            assert value in classes, name
    assert EligibilityCode in AGENT_WIRE.schema.enums


#: Where a dataclass inside a message may come from: plain values only.
_VALUE_MODULES = frozenset({messages.__name__, protocol.__name__, Device.__module__,
                            EngineLoad.__module__, EngineGauges.__module__,
                            WorkerLaunch.__module__, EngineKvEvents.__module__})
_ATOMS = (str, int, float, bool, type(None))
_STRING_MAP = typing.Mapping[str, str]


def _plain(annotation, seen: set) -> list[str]:
    """What in ``annotation`` is not a plain value (empty when it all is)."""
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType, tuple):
        return [bad for arg in typing.get_args(annotation) if arg is not Ellipsis
                for bad in _plain(arg, seen)]
    if origin is collections.abc.Mapping and typing.get_args(annotation) == (str, str):
        return []
    if annotation in _ATOMS or (isinstance(annotation, type)
                                and issubclass(annotation, enum.Enum)):
        return []
    if dataclasses.is_dataclass(annotation) and annotation.__module__ in _VALUE_MODULES:
        if annotation in seen:
            return []
        seen.add(annotation)
        hints = typing.get_type_hints(annotation)
        return [bad for field in dataclasses.fields(annotation)
                for bad in _plain(hints[field.name], seen)]
    return [repr(annotation)]


@pytest.mark.parametrize("message", sorted(AGENT_WIRE.schema.messages.items()),
                         ids=lambda item: item[0])
def test_no_message_holds_a_live_object(message):
    assert _plain(message[1], set()) == []


def test_the_guard_reports_a_live_object():
    leaky = dataclasses.make_dataclass(
        "Leaky", [("worker", object), ("env", typing.Mapping[str, object], None)], frozen=True)
    leaky.__module__ = protocol.__name__
    assert len(_plain(leaky, set())) == 2


@pytest.mark.parametrize("url, secure", [
    ("https://gpu-b.example:8724", True), ("http://127.0.0.1:9", True),
    ("http://localhost:9", True), ("http://[::1]:9", True),
    ("http://gpu-b.example:8724", False), ("https://", False), ("ftp://h", False),
    ("https://[", False), ("http://[::1", False), ("", False)])
def test_a_secure_url_is_https_or_plain_to_loopback(url, secure):
    assert AgentPaths.secure(url) is secure
