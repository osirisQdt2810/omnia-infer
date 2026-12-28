"""The agent messages are wire-ready (D10): each one survives ``Codec`` and JSON unchanged, and
holds only plain values, never a live object."""

from __future__ import annotations

import dataclasses
import enum
import json
import types
import typing

import pytest

from omnia_infer.client.codec import Codec
from omnia_infer.core.contracts.agent import messages
from omnia_infer.core.contracts.agent.messages import (
    DeviceReport,
    LoadOrder,
    LoadSnapshot,
    ReplicaLoad,
    ReplicaReport,
    ReplicaState,
    SliceReport,
)
from omnia_infer.core.contracts.engine.gauges import EngineLoad
from omnia_infer.core.devices.base import Device, Eligibility

CARD = Device(backend="nvidia", index=1, name="A5000", memory_total_mib=24564,
              memory_used_mib=900, utilization_pct=12, has_compute_apps=True,
              env=(("CUDA_VISIBLE_DEVICES", "1"), ("X", "y")), owners_known=True,
              own_apps=1, foreign_apps=2)

EXAMPLES = [
    DeviceReport(CARD, Eligibility(False, Eligibility.FOREIGN)),
    SliceReport("nvidia", (DeviceReport(CARD, Eligibility(True, Eligibility.IDLE)),
                           DeviceReport(dataclasses.replace(CARD, index=0, exclusive=True),
                                        Eligibility(True, Eligibility.OFF)))),
    SliceReport("cpu"),
    ReplicaReport("qwen#1", "qwen", ReplicaState.READY, device=CARD, offload=0.25, port=41000,
                  idle_seconds=12.5),
    ReplicaReport("qwen#2", "qwen", ReplicaState.STOPPED),
    LoadOrder("qwen#1", CARD, 0.1),
    ReplicaLoad("qwen#1", "qwen", EngineLoad(3, 1, 0.42)),
    ReplicaLoad("whisper#3", "whisper", EngineLoad()),
    LoadSnapshot("local", (ReplicaLoad("qwen#1", "qwen", EngineLoad(0, 0, 0.0)),)),
    LoadSnapshot("local"),
]


@pytest.mark.parametrize("message", EXAMPLES, ids=lambda m: type(m).__name__)
def test_each_message_survives_codec_and_json(message):
    wire = json.loads(json.dumps(Codec.encode(message)))
    assert Codec.decode(type(message), wire) == message


@pytest.mark.parametrize("state", list(ReplicaState))
def test_a_replica_state_travels_as_its_value(state):
    report = ReplicaReport("m#1", "m", state)
    wire = json.loads(json.dumps(Codec.encode(report)))
    assert wire["state"] == state.value
    assert Codec.decode(ReplicaReport, wire).state is state


def test_running_is_every_state_but_stopped():
    assert [s for s in ReplicaState if ReplicaReport("m#1", "m", s).running] == [
        ReplicaState.STARTING, ReplicaState.READY, ReplicaState.DRAINING]


#: Where a dataclass inside a message may come from: plain values only.
_VALUE_MODULES = frozenset({messages.__name__, Device.__module__, EngineLoad.__module__})
_ATOMS = (str, int, float, bool, type(None))


def _plain(annotation, seen: set) -> list[str]:
    """What in ``annotation`` is not a plain value (empty when it all is)."""
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType, tuple):
        return [bad for arg in typing.get_args(annotation) if arg is not Ellipsis
                for bad in _plain(arg, seen)]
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


def test_no_message_holds_a_live_object():
    defined = [value for value in vars(messages).values()
               if isinstance(value, type) and value.__module__ == messages.__name__]
    assert defined
    for message in defined:
        if dataclasses.is_dataclass(message):
            assert _plain(message, set()) == [], message.__name__


def test_the_guard_reports_a_live_object():
    leaky = dataclasses.make_dataclass(
        "Leaky", [("worker", object),
                  ("when", typing.Optional[typing.Callable[[], None]], None)], frozen=True)
    leaky.__module__ = messages.__name__
    assert len(_plain(leaky, set())) == 2
