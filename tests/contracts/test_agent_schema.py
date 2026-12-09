"""The agent protocol's dataclasses against ``contracts/omnia/agent/v1/agent.proto`` (D10): the
descriptor set ``buf build`` writes from it, read with the stdlib only. Every wire dataclass
has exactly its message's fields, by proto name, type, cardinality and presence; every enum
its values; every oneof its members; and every default is the proto zero value (the required
launch fields aside), so a peer that leaves zero fields out never changes a meaning."""

from __future__ import annotations

import dataclasses
import enum
import json
from pathlib import Path

import pytest

from omnia_infer.inference.agents.protocol import AGENT_WIRE

ROOT = Path(__file__).resolve().parents[2]
DESCRIPTOR = ROOT / "contracts" / "omnia" / "agent" / "v1" / "agent.descriptor.json"
PACKAGE = ".omnia.agent.v1."
#: Our scalar types -> their proto field type (every integer is uint32: D10, no 64-bit).
SCALARS = {str: "TYPE_STRING", int: "TYPE_UINT32", float: "TYPE_DOUBLE", bool: "TYPE_BOOL"}


def _file() -> dict:
    [file] = json.loads(DESCRIPTOR.read_text(encoding="utf-8"))["file"]
    assert file["package"] == PACKAGE.strip(".") and file["syntax"] == "proto3"
    return file


FILE = _file()
MESSAGES = {m["name"]: m for m in FILE["messageType"]}
ENUMS = {e["name"]: e for e in FILE["enumType"]}
CLASS_NAMES = {cls: name for name, cls in AGENT_WIRE.schema.messages.items()}


def _enum_name(typ: type) -> str:
    """``REPLICA_STATE_`` -> ``ReplicaState``."""
    return "".join(word.title() for word in AGENT_WIRE.schema.enums[typ].strip("_").split("_"))


def _expected(field) -> dict:
    """What the descriptor should say of one wire field."""
    if field.kind in ("map", "pairs"):
        return {"label": "LABEL_REPEATED", "type": "TYPE_MESSAGE", "map": True}
    kind = field.item_kind if field.kind == "repeated" else field.kind
    label = "LABEL_REPEATED" if field.kind == "repeated" else "LABEL_OPTIONAL"
    if kind == "message":
        return {"label": label, "type": "TYPE_MESSAGE",
                "typeName": PACKAGE + CLASS_NAMES[field.type]}
    if kind == "enum":
        return {"label": label, "type": "TYPE_ENUM", "typeName": PACKAGE + _enum_name(field.type)}
    described = {"label": label, "type": SCALARS[field.type]}
    if field.optional:
        described["proto3Optional"] = True
    return described


def _described(message: dict, proto: dict) -> dict:
    described = {"label": proto["label"], "type": proto["type"]}
    if proto["type"] in ("TYPE_MESSAGE", "TYPE_ENUM"):
        nested = {n["name"]: n for n in message.get("nestedType", [])}
        entry = nested.get(proto["typeName"].rsplit(".", 1)[-1])
        if entry is not None and entry.get("options", {}).get("mapEntry"):
            return {"label": proto["label"], "type": proto["type"], "map": True}
        described["typeName"] = proto["typeName"]
    if proto.get("proto3Optional"):
        described["proto3Optional"] = True
    return described


def test_every_message_of_the_schema_is_a_dataclass_and_back():
    assert set(MESSAGES) == set(AGENT_WIRE.schema.messages)
    assert {_enum_name(t) for t in AGENT_WIRE.schema.enums} == set(ENUMS)
    assert [m["name"] for m in FILE["service"][0]["method"]] == ["Register", "Report",
                                                                  "PollCommands"]


@pytest.mark.parametrize("name", sorted(AGENT_WIRE.schema.messages))
def test_each_dataclass_has_exactly_its_messages_fields(name):
    cls, message = AGENT_WIRE.schema.messages[name], MESSAGES[name]
    ours = {f.wire: _expected(f) for f in AGENT_WIRE.fields(cls)}
    theirs = {p["name"]: _described(message, p) for p in message.get("field", [])}
    assert ours == theirs


@pytest.mark.parametrize("name", sorted(AGENT_WIRE.schema.messages))
def test_each_oneof_has_its_members(name):
    cls, message = AGENT_WIRE.schema.messages[name], MESSAGES[name]
    fields = message.get("field", [])
    real = [o["name"] for i, o in enumerate(message.get("oneofDecl", []))
            if not any(f.get("oneofIndex") == i and f.get("proto3Optional") for f in fields)]
    theirs = {o: tuple(f["name"] for f in fields if f.get("oneofIndex") == i
                       and not f.get("proto3Optional"))
              for i, o in enumerate(o["name"] for o in message.get("oneofDecl", []))
              if o in real}
    ours = {o: tuple(AGENT_WIRE.schema.names.get((cls, m), m) for m in members)
            for o, members in AGENT_WIRE.schema.oneofs.get(cls, {}).items()}
    assert ours == theirs


@pytest.mark.parametrize("typ", sorted(AGENT_WIRE.schema.enums, key=lambda t: t.__name__),
                         ids=lambda t: t.__name__)
def test_each_enum_has_its_values_in_order(typ):
    values = sorted(ENUMS[_enum_name(typ)]["value"], key=lambda v: v.get("number", 0))
    assert [v["name"] for v in values] == AGENT_WIRE.enum_names(typ)
    assert [v.get("number", 0) for v in values] == list(range(len(values)))


def _zero(field: dataclasses.Field, cls: type) -> bool:
    if field.default is not dataclasses.MISSING:
        value = field.default
    elif field.default_factory is not dataclasses.MISSING:
        value = field.default_factory()
    else:
        return True  # no default: always written by the code that builds it
    if isinstance(value, enum.Enum):
        return value.name == "UNSPECIFIED"
    if dataclasses.is_dataclass(value):
        return AGENT_WIRE.encode(value) == {}
    return value is None or value in ("", 0, 0.0, False) or value in ((), {})


@pytest.mark.parametrize("name", sorted(AGENT_WIRE.schema.messages))
def test_every_default_is_the_proto_zero_value(name):
    cls = AGENT_WIRE.schema.messages[name]
    required = set(AGENT_WIRE.schema.required.get(cls, ()))
    assert [f.name for f in dataclasses.fields(cls)
            if f.name not in required and not _zero(f, cls)] == []


def test_the_required_fields_are_named_in_the_schema():
    launch = MESSAGES["WorkerLaunch"]
    names = {f["name"] for f in launch["field"]}
    assert set(AGENT_WIRE.schema.required[AGENT_WIRE.schema.messages["WorkerLaunch"]]) <= names


def test_the_launch_secrets_are_redacted_in_the_schema():
    fields = {f["name"]: f for f in MESSAGES["WorkerLaunch"]["field"]}
    assert fields["argv"]["options"]["debugRedact"] and fields["env"]["options"]["debugRedact"]


def test_the_check_reports_a_drifted_field():
    @dataclasses.dataclass(frozen=True)
    class Drifted:
        epoch: int = 0
        lease_seconds: str = ""

    message = MESSAGES["Lease"]
    ours = {f.wire: _expected(f) for f in AGENT_WIRE.fields(Drifted)}
    theirs = {p["name"]: _described(message, p) for p in message["field"]}
    assert ours != theirs
