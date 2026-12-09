"""``ProtoJson``: the portable proto3 JSON subset the agent protocol speaks: zero values left out
and read back as zero (never as a dataclass default), presence for ``Optional``, lowerCamelCase
and ``null`` read, unknown fields and enum names tolerated, ``uint32`` and finite numbers only,
at most one oneof member, and required fields checked apart from decoding."""

from __future__ import annotations

import dataclasses
import enum
import json
from typing import Optional

import pytest

from omnia_infer.inference.agents.wire import UINT32_MAX, ProtoJson, WireError, WireSchema


class Color(str, enum.Enum):
    UNSPECIFIED = "unspecified"
    RED = "red"
    BLUE = "blue"


class Mood(str, enum.Enum):
    """No unspecified member: an unknown name reads as the schema's ``unknown`` one."""

    CALM = "calm"
    ANGRY = "angry"


@dataclasses.dataclass(frozen=True)
class Inner:
    label: str = ""
    count: int = 0


@dataclasses.dataclass(frozen=True)
class Outer:
    name: str = "a python default"
    ratio: float = 0.0
    on: bool = False
    color: Color = Color.UNSPECIFIED
    mood: Mood = Mood.CALM
    tags: tuple[str, ...] = ()
    inners: tuple[Inner, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    extra: dict = dataclasses.field(default_factory=dict)
    inner: Inner = Inner()
    maybe: Optional[int] = None
    picked: Optional[Inner] = None
    other: Optional[Inner] = None
    shade: str = "unspecified"


WIRE = ProtoJson(WireSchema(
    messages={"Outer": Outer, "Inner": Inner},
    names={(Outer, "ratio"): "ratio_fraction"},
    enums={Color: "COLOR_", Mood: "MOOD_"},
    string_enums={(Outer, "shade"): Color},
    unknown={Mood: Mood.CALM},
    oneofs={Outer: {"choice": ("picked", "other")}},
    required={Inner: ("label",)}))


def _round(obj):
    return WIRE.decode(type(obj), json.loads(json.dumps(WIRE.encode(obj))))


def test_zero_fields_are_left_out_and_read_back_as_zero():
    assert WIRE.encode(Outer(name="")) == {"mood": "MOOD_CALM"}, "CALM is number 1, not 0"
    assert WIRE.decode(Outer, {}).name == "", "absent is the zero value, not the default"


def test_everything_set_round_trips():
    full = Outer("x", 0.5, True, Color.RED, Mood.ANGRY, ("a", "b"), (Inner("i", 2),),
                 (("K", "v"),), {"e": "f"}, Inner("j"), 0, Inner(), None, "blue")
    assert _round(full) == full
    wire = WIRE.encode(full)
    assert wire["ratio_fraction"] == 0.5 and wire["color"] == "COLOR_RED"
    assert wire["env"] == {"K": "v"} and wire["shade"] == "COLOR_BLUE"
    assert wire["maybe"] == 0, "an Optional set to zero is present"
    assert wire["picked"] == {}, "an Optional message set to its zero value is present"


def test_lower_camel_case_and_null_are_read():
    read = WIRE.decode(Outer, {"ratioFraction": 0.25, "tags": None, "maybe": None,
                               "inner": {"label": "x"}})
    assert (read.ratio, read.tags, read.maybe, read.inner.label) == (0.25, (), None, "x")


def test_unknown_fields_and_enum_names_are_tolerated():
    read = WIRE.decode(Outer, {"whatever": [1, 2], "color": "COLOR_PURPLE",
                               "mood": "MOOD_SLEEPY", "shade": "COLOR_GREEN"})
    assert (read.color, read.mood, read.shade) == (Color.UNSPECIFIED, Mood.CALM, "unspecified")


def test_enums_are_read_by_number_too():
    assert WIRE.decode(Outer, {"color": 2, "mood": 2}).color is Color.BLUE
    assert WIRE.decode(Outer, {"mood": 2}).mood is Mood.ANGRY
    assert WIRE.decode(Outer, {"color": 9}).color is Color.UNSPECIFIED


def test_integers_may_come_as_strings_or_integral_floats():
    assert WIRE.decode(Inner, {"count": "7"}).count == 7
    assert WIRE.decode(Inner, {"count": 7.0}).count == 7


@pytest.mark.parametrize("bad", [-1, UINT32_MAX + 1, 1.5, "x", True])
def test_an_integer_out_of_uint32_is_refused(bad):
    with pytest.raises(WireError):
        WIRE.decode(Inner, {"count": bad})
    if not isinstance(bad, str):
        with pytest.raises(WireError):
            WIRE.encode(Inner(count=bad))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_float_must_be_finite(bad):
    with pytest.raises(WireError):
        WIRE.encode(Outer(ratio=bad))
    with pytest.raises(WireError):
        WIRE.decode(Outer, {"ratio_fraction": "NaN"})


@pytest.mark.parametrize("data", [[], "x", {"tags": "a"}, {"env": ["a"]}, {"on": "yes"},
                                  {"inner": 3}, {"name": 5}])
def test_the_wrong_shape_is_refused(data):
    with pytest.raises(WireError):
        WIRE.decode(Outer if isinstance(data, dict) else Inner, data)


def test_two_members_of_one_oneof_are_refused_both_ways():
    with pytest.raises(WireError, match="choice"):
        WIRE.decode(Outer, {"picked": {}, "other": {}})
    with pytest.raises(WireError, match="choice"):
        WIRE.encode(Outer(picked=Inner(), other=Inner()))


def test_required_fields_are_checked_apart_from_decoding():
    inner = WIRE.decode(Inner, {"count": 1})
    with pytest.raises(WireError, match="Inner.label is required"):
        WIRE.validate(inner)
    WIRE.validate(Inner("set"))


def test_loads_refuses_what_is_not_json():
    with pytest.raises(WireError, match="not JSON"):
        WIRE.loads(Inner, b"{")
    assert WIRE.loads(Inner, WIRE.dumps(Inner("x", 2))) == Inner("x", 2)


def test_dumps_is_compact_and_sorted():
    assert WIRE.dumps(Inner("x", 2)) == b'{"count":2,"label":"x"}'
