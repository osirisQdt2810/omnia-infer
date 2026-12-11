"""``ProtoJson``: frozen dataclasses written and read as proto3 JSON (D10), the wire of every
contract between processes (``agent.v1``, ``routing.v1``), with no protobuf runtime: a
:class:`WireSchema` says only where a dataclass differs from its message (a field's proto name,
an enum's value prefix, a oneof, a required field).

The rules are the portable subset of proto3 JSON that ``contracts/conformance`` pins:

- proto field names in snake_case are written; lowerCamelCase is read too;
- a field at its zero value is not written, and a missing field (or ``null``) reads as its
  zero value, never as the dataclass's own default; an ``Optional`` field has presence: None is
  not written, anything else is, zero included;
- unknown fields are ignored, and an unknown enum name reads as the enum's unspecified value;
- enums are written as their proto value names (``REPLICA_STATE_READY``); a number is read too;
- integers are ``uint32`` (never 64-bit, which proto3 JSON writes as strings), floats finite;
- a oneof has at most one member set: two is a :class:`WireError`, none an unknown kind.

Holds: ``WireError``, ``WireSchema``, ``ProtoJson``.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import enum
import functools
import json
import math
import typing
from typing import Any, Mapping, Optional, Union

#: The largest ``uint32``: every integer of the protocol is one.
UINT32_MAX = 2 ** 32 - 1
_NONE_TYPE = type(None)
_SCALARS = (str, int, float, bool)


class WireError(ValueError):
    """A body is not a valid message: not an object, a value of the wrong type, a number out of
    range or not finite, two members of one oneof, or a required field left at zero."""


@dataclasses.dataclass(frozen=True)
class WireSchema:
    """How one protocol's dataclasses are written: what differs from "the field's own name and
    type". ``messages`` names every message class by its proto name."""

    messages: Mapping[str, type]
    #: ``(class, attribute)`` -> its proto field name, where they differ.
    names: Mapping[tuple[type, str], str] = dataclasses.field(default_factory=dict)
    #: Enum class -> its proto value prefix (``REPLICA_STATE_``): a member is ``prefix + name``.
    enums: Mapping[type, str] = dataclasses.field(default_factory=dict)
    #: ``(class, attribute)`` -> the enum a ``str`` field is carried as (by its members' values).
    string_enums: Mapping[tuple[type, str], type] = dataclasses.field(default_factory=dict)
    #: Enum class with no ``UNSPECIFIED`` member -> the member an unknown name reads as.
    unknown: Mapping[type, enum.Enum] = dataclasses.field(default_factory=dict)
    #: Class -> its oneofs: oneof name -> the attributes that are its members.
    oneofs: Mapping[type, Mapping[str, tuple[str, ...]]] = dataclasses.field(
        default_factory=dict)
    #: Class -> the attributes :meth:`ProtoJson.validate` requires to be set (not zero).
    required: Mapping[type, tuple[str, ...]] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class _Field:
    """One dataclass field as it travels."""

    attr: str
    wire: str
    #: ``scalar``, ``enum``, ``message``, ``repeated``, ``map`` (a ``Mapping[str, str]``) or
    #: ``pairs`` (a map held as a tuple of ``(key, value)`` pairs).
    kind: str
    #: The scalar type, enum or dataclass; a repeated field's item type.
    type: Any
    #: Has presence (``Optional``): None is not written, any other value is.
    optional: bool = False
    #: A repeated field's items: ``scalar``, ``enum`` or ``message``.
    item_kind: str = ""
    #: An enum field held as its members' values (a ``str``), not as members.
    strings: bool = False

    @functools.cached_property
    def camel(self) -> str:
        head, *rest = self.wire.split("_")
        return head + "".join(word.title() for word in rest)


class ProtoJson:
    """Writes and reads one :class:`WireSchema`'s dataclasses as proto3 JSON."""

    def __init__(self, schema: WireSchema) -> None:
        self.schema = schema

    # --- the field table -----------------------------------------------------------------------
    @functools.lru_cache(maxsize=None)  # noqa: B019 - one table per class, for the codec's life
    def fields(self, cls: type) -> tuple[_Field, ...]:
        """``cls``'s fields as they travel, in declaration order."""
        hints = typing.get_type_hints(cls)
        return tuple(self._field(cls, f.name, hints[f.name]) for f in dataclasses.fields(cls))

    def _field(self, cls: type, attr: str, annotation: Any) -> _Field:
        wire = self.schema.names.get((cls, attr), attr)
        optional = False
        if typing.get_origin(annotation) is Union:
            members = [a for a in typing.get_args(annotation) if a is not _NONE_TYPE]
            optional, annotation = True, members[0]
        string_enum = self.schema.string_enums.get((cls, attr))
        if string_enum is not None:
            return _Field(attr, wire, "enum", string_enum, optional, strings=True)
        origin, args = typing.get_origin(annotation), typing.get_args(annotation)
        if origin in (tuple, list) and args and typing.get_origin(args[0]) is tuple:
            return _Field(attr, wire, "pairs", str, optional)
        if origin in (tuple, list):
            item = args[0] if args else str
            return _Field(attr, wire, "repeated", item, optional, self._kind(item))
        if origin in (dict, collections.abc.Mapping) or annotation is dict:
            return _Field(attr, wire, "map", str, optional)
        return _Field(attr, wire, self._kind(annotation), annotation, optional)

    @staticmethod
    def _kind(annotation: Any) -> str:
        if dataclasses.is_dataclass(annotation):
            return "message"
        if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
            return "enum"
        if annotation in _SCALARS:
            return "scalar"
        raise TypeError(f"{annotation!r} has no proto3 JSON form")

    def oneof_of(self, cls: type, attr: str) -> str:
        """The oneof ``attr`` belongs to; "" for none."""
        groups = self.schema.oneofs.get(cls, {})
        return next((name for name, members in groups.items() if attr in members), "")

    # --- writing -------------------------------------------------------------------------------
    def encode(self, obj: Any) -> dict:
        """``obj`` as a proto3 JSON object: zero fields left out.

        Raises:
            WireError: a value is out of range, not finite, of the wrong type, or two members of
                one oneof are set.
        """
        cls = type(obj)
        out: dict[str, Any] = {}
        for field in self.fields(cls):
            value = getattr(obj, field.attr)
            if value is None and field.optional:
                continue
            written = self._write(field, value)
            if written is not None or field.optional:
                out[field.wire] = written if written is not None else self._present_zero(field)
        for name, members in self.schema.oneofs.get(cls, {}).items():
            if sum(1 for m in members if getattr(obj, m) is not None) > 1:
                raise WireError(f"{cls.__name__}: more than one member of {name} is set")
        return out

    def dumps(self, obj: Any) -> bytes:
        """``obj`` as compact proto3 JSON bytes."""
        return json.dumps(self.encode(obj), sort_keys=True, allow_nan=False,
                          separators=(",", ":")).encode()

    def _write(self, field: _Field, value: Any) -> Any:
        """``value`` as written; None when it is the zero value (left out)."""
        if field.kind == "repeated":
            items = [self._item(field.item_kind, field.type, v, field.attr) for v in value]
            return items or None
        if field.kind in ("map", "pairs"):
            pairs = value.items() if field.kind == "map" else value
            written = {self._check(str, k, field.attr): self._check(str, v, field.attr)
                       for k, v in pairs}
            return written or None
        written = self._item(field.kind, field.type, value, field.attr)
        if field.kind == "message":
            return written or None
        if field.kind == "enum":
            return None if written == self.enum_names(field.type)[0] else written
        zero = self._zero(field.type)
        return None if written == zero and type(written) is type(zero) else written

    def _present_zero(self, field: _Field) -> Any:
        """What an ``Optional`` field set to its zero value is written as."""
        if field.kind == "message":
            return {}
        if field.kind == "enum":
            return self.enum_names(field.type)[0]
        return self._zero(field.type)

    def _item(self, kind: str, typ: Any, value: Any, attr: str) -> Any:
        if kind == "message":
            return self.encode(value)
        if kind == "enum":
            member = value if isinstance(value, typ) else self._member_of_value(typ, value, attr)
            return self.schema.enums[typ] + member.name
        return self._check(typ, value, attr)

    @staticmethod
    def _member_of_value(typ: type, value: Any, attr: str) -> enum.Enum:
        try:
            return typ(value)
        except ValueError:
            raise WireError(f"{attr}: {value!r} is not one of {typ.__name__}") from None

    @staticmethod
    def _check(typ: type, value: Any, attr: str) -> Any:
        if typ is bool:
            if not isinstance(value, bool):
                raise WireError(f"{attr}: expected a bool, got {value!r}")
            return value
        if typ is int:
            if isinstance(value, bool) or not isinstance(value, int) \
                    or not 0 <= value <= UINT32_MAX:
                raise WireError(f"{attr}: expected a uint32, got {value!r}")
            return value
        if typ is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value):
                raise WireError(f"{attr}: expected a finite number, got {value!r}")
            return float(value)
        if not isinstance(value, str):
            raise WireError(f"{attr}: expected a string, got {value!r}")
        return value

    @staticmethod
    def _zero(typ: type) -> Any:
        return {str: "", int: 0, float: 0.0, bool: False}[typ]

    # --- reading -------------------------------------------------------------------------------
    def decode(self, cls: type, data: Any) -> Any:
        """``data`` (parsed JSON) as ``cls``: what is missing reads as its zero value.

        Raises:
            WireError: ``data`` is not a valid ``cls``.
        """
        if not isinstance(data, dict):
            raise WireError(f"{cls.__name__} expects an object, got {type(data).__name__}")
        values = {}
        for field in self.fields(cls):
            raw = data.get(field.wire)
            if raw is None:
                raw = data.get(field.camel)
            values[field.attr] = self._read(field, raw)
        for name, members in self.schema.oneofs.get(cls, {}).items():
            if sum(1 for m in members if values[m] is not None) > 1:
                raise WireError(f"{cls.__name__}: more than one member of {name} is set")
        return cls(**values)

    def loads(self, cls: type, body: bytes) -> Any:
        """``body`` (JSON bytes) as ``cls``.

        Raises:
            WireError: it is not JSON, or not a valid ``cls``.
        """
        try:
            data = json.loads(body)
        except ValueError as exc:
            raise WireError(f"not JSON: {exc}") from None
        return self.decode(cls, data)

    def validate(self, obj: Any) -> None:
        """Raise unless every field :attr:`WireSchema.required` names for ``obj``'s class is set.

        Raises:
            WireError: one is left at its zero value.
        """
        for attr in self.schema.required.get(type(obj), ()):
            value = getattr(obj, attr)
            if value is None or value == "" or (not isinstance(value, bool) and value == 0):
                raise WireError(f"{type(obj).__name__}.{attr} is required")

    def _read(self, field: _Field, raw: Any) -> Any:
        if raw is None:
            return None if field.optional else self._absent(field)
        if field.kind == "repeated":
            if not isinstance(raw, list):
                raise WireError(f"{field.wire}: expected a list, got {type(raw).__name__}")
            return tuple(self._read_item(field.item_kind, field.type, v, field.wire)
                         for v in raw if v is not None)
        if field.kind in ("map", "pairs"):
            if not isinstance(raw, dict):
                raise WireError(f"{field.wire}: expected an object, got {type(raw).__name__}")
            pairs = {self._check(str, k, field.wire): self._check(str, v, field.wire)
                     for k, v in raw.items()}
            return pairs if field.kind == "map" else tuple(pairs.items())
        if field.kind == "enum":
            return self._read_enum(field.type, raw, field.wire, field.strings)
        return self._read_item(field.kind, field.type, raw, field.wire)

    def _absent(self, field: _Field) -> Any:
        if field.kind == "repeated" or field.kind == "pairs":
            return ()
        if field.kind == "map":
            return {}
        if field.kind == "message":
            return self.decode(field.type, {})
        if field.kind == "enum":
            return self._unspecified(field.type, field.strings)
        return self._zero(field.type)

    def _read_item(self, kind: str, typ: Any, raw: Any, name: str) -> Any:
        if kind == "message":
            return self.decode(typ, raw)
        if kind == "enum":
            return self._read_enum(typ, raw, name)
        if typ is int and isinstance(raw, (float, str)) and not isinstance(raw, bool):
            raw = self._integral(raw, name)
        elif typ is float and isinstance(raw, str):
            raw = self._number(raw, name)
        return self._check(typ, raw, name)

    @staticmethod
    def _integral(raw: Union[float, str], name: str) -> int:
        try:
            number = float(raw)
        except ValueError:
            raise WireError(f"{name}: expected a uint32, got {raw!r}") from None
        if not math.isfinite(number) or number != int(number):
            raise WireError(f"{name}: expected a uint32, got {raw!r}")
        return int(number)

    @staticmethod
    def _number(raw: str, name: str) -> float:
        try:
            return float(raw)
        except ValueError:
            raise WireError(f"{name}: expected a number, got {raw!r}") from None

    def _read_enum(self, typ: type, raw: Any, name: str, strings: bool = False) -> Any:
        names = self.enum_names(typ)
        if isinstance(raw, bool) or not isinstance(raw, (str, int)):
            raise WireError(f"{name}: expected an enum name, got {raw!r}")
        index = raw if isinstance(raw, int) else (names.index(raw) if raw in names else 0)
        members = self._members_in_wire_order(typ)
        member = members[index] if 0 <= index < len(members) else None
        if member is None:
            return self._unspecified(typ, strings)
        return member.value if strings else member

    @functools.lru_cache(maxsize=None)  # noqa: B019 - one list per enum, for the codec's life
    def _members_in_wire_order(self, typ: type) -> list[Optional[enum.Enum]]:
        """The members by proto number: 0 is the unspecified value (None when it has none)."""
        members = [m for m in typ if m.name != "UNSPECIFIED"]
        unspecified = next((m for m in typ if m.name == "UNSPECIFIED"), None)
        return [unspecified, *members]

    @functools.lru_cache(maxsize=None)  # noqa: B019 - one list per enum, for the codec's life
    def enum_names(self, typ: type) -> list[str]:
        """Every proto value name of ``typ``, by number: ``<PREFIX>UNSPECIFIED`` first."""
        prefix = self.schema.enums[typ]
        return [prefix + (m.name if m is not None else "UNSPECIFIED")
                for m in self._members_in_wire_order(typ)]

    def _unspecified(self, typ: type, strings: bool = False) -> Any:
        member = next((m for m in typ if m.name == "UNSPECIFIED"), None)
        if member is None:
            member = self.schema.unknown[typ]
        return member.value if strings else member
