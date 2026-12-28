"""``DescriptorCheck``: one protocol's dataclasses against the descriptor set ``buf build``
writes from its schema (D10), read with the stdlib only: every wire dataclass has exactly its
message's fields, by proto name, type, cardinality and presence; every enum its values; every
oneof its members; and every default is the proto zero value (required fields aside), so a peer
that leaves zero fields out never changes a meaning. Each protocol's schema test runs it."""

from __future__ import annotations

import dataclasses
import enum
import json
from pathlib import Path

from omnia_infer.core.contracts.wire import ProtoJson

ROOT = Path(__file__).resolve().parents[2]
#: Our scalar types -> their proto field type (every integer is uint32: D10, no 64-bit).
SCALARS = {str: "TYPE_STRING", int: "TYPE_UINT32", float: "TYPE_DOUBLE", bool: "TYPE_BOOL"}


class DescriptorCheck:
    """One protocol: its wire and its checked-in descriptor set (one file)."""

    def __init__(self, wire: ProtoJson, descriptor: str, package: str) -> None:
        self.wire = wire
        [self.file] = json.loads((ROOT / descriptor).read_text(encoding="utf-8"))["file"]
        assert self.file["package"] == package and self.file["syntax"] == "proto3"
        self.package = f".{package}."
        self.messages = {m["name"]: m for m in self.file["messageType"]}
        self.enums = {e["name"]: e for e in self.file["enumType"]}
        self.class_names = {cls: name for name, cls in wire.schema.messages.items()}

    def enum_name(self, typ: type) -> str:
        """``REPLICA_STATE_`` -> ``ReplicaState``."""
        return "".join(word.title()
                       for word in self.wire.schema.enums[typ].strip("_").split("_"))

    def methods(self) -> list[str]:
        return [m["name"] for m in self.file["service"][0]["method"]]

    def expected(self, field) -> dict:
        """What the descriptor should say of one wire field."""
        if field.kind in ("map", "pairs"):
            return {"label": "LABEL_REPEATED", "type": "TYPE_MESSAGE", "map": True}
        kind = field.item_kind if field.kind == "repeated" else field.kind
        label = "LABEL_REPEATED" if field.kind == "repeated" else "LABEL_OPTIONAL"
        if kind == "message":
            return {"label": label, "type": "TYPE_MESSAGE",
                    "typeName": self.package + self.class_names[field.type]}
        if kind == "enum":
            return {"label": label, "type": "TYPE_ENUM",
                    "typeName": self.package + self.enum_name(field.type)}
        described = {"label": label, "type": SCALARS[field.type]}
        if field.optional:
            described["proto3Optional"] = True
        return described

    @staticmethod
    def described(message: dict, proto: dict) -> dict:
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

    def fields(self, name: str, cls: type = None) -> tuple[dict, dict]:
        """``(ours, theirs)``: message ``name``'s fields as the dataclass (``cls``, else the
        schema's) and as the descriptor say them."""
        cls = cls or self.wire.schema.messages[name]
        message = self.messages[name]
        ours = {f.wire: self.expected(f) for f in self.wire.fields(cls)}
        theirs = {p["name"]: self.described(message, p) for p in message.get("field", [])}
        return ours, theirs

    def oneofs(self, name: str) -> tuple[dict, dict]:
        cls, message = self.wire.schema.messages[name], self.messages[name]
        fields = message.get("field", [])
        real = [o["name"] for i, o in enumerate(message.get("oneofDecl", []))
                if not any(f.get("oneofIndex") == i and f.get("proto3Optional") for f in fields)]
        theirs = {o: tuple(f["name"] for f in fields if f.get("oneofIndex") == i
                           and not f.get("proto3Optional"))
                  for i, o in enumerate(o["name"] for o in message.get("oneofDecl", []))
                  if o in real}
        ours = {o: tuple(self.wire.schema.names.get((cls, m), m) for m in members)
                for o, members in self.wire.schema.oneofs.get(cls, {}).items()}
        return ours, theirs

    def enum_values(self, typ: type) -> tuple[list, list]:
        """``(names, numbers)`` of ``typ``'s values in the descriptor, by number."""
        values = sorted(self.enums[self.enum_name(typ)]["value"],
                        key=lambda v: v.get("number", 0))
        return [v["name"] for v in values], [v.get("number", 0) for v in values]

    def not_zero_defaults(self, name: str) -> list[str]:
        """The fields of ``name`` whose default is not the proto zero value."""
        cls = self.wire.schema.messages[name]
        required = set(self.wire.schema.required.get(cls, ()))
        return [f.name for f in dataclasses.fields(cls)
                if f.name not in required and not self._zero(f)]

    def _zero(self, field: dataclasses.Field) -> bool:
        if field.default is not dataclasses.MISSING:
            value = field.default
        elif field.default_factory is not dataclasses.MISSING:
            value = field.default_factory()
        else:
            return True  # no default: always written by the code that builds it
        if isinstance(value, enum.Enum):
            return value.name == "UNSPECIFIED"
        if dataclasses.is_dataclass(value):
            return self.wire.encode(value) == {}
        return value is None or value in ("", 0, 0.0, False) or value in ((), {})
