"""The gateway channel's dataclasses against ``contracts/omnia/gateway/v1/gateway.proto`` (D10,
D30), by :class:`~tests.contracts.descriptor.DescriptorCheck`."""

from __future__ import annotations

import pytest

from omnia_infer.inference.serving.gateway.messages import GATEWAY_WIRE, Frame
from tests.contracts.descriptor import DescriptorCheck

CHECK = DescriptorCheck(GATEWAY_WIRE, "contracts/omnia/gateway/v1/gateway.descriptor.json",
                        "omnia.gateway.v1")
NAMES = sorted(GATEWAY_WIRE.schema.messages)


def test_every_message_of_the_schema_is_a_dataclass_and_back():
    assert set(CHECK.messages) == set(GATEWAY_WIRE.schema.messages)
    assert {CHECK.enum_name(t) for t in GATEWAY_WIRE.schema.enums} == set(CHECK.enums)
    assert CHECK.methods() == ["Connect"]


def test_connect_is_a_stream_both_ways():
    [method] = CHECK.file["service"][0]["method"]
    assert method.get("clientStreaming") and method.get("serverStreaming")
    assert method["inputType"] == method["outputType"] == ".omnia.gateway.v1.Frame"


@pytest.mark.parametrize("name", NAMES)
def test_each_dataclass_has_exactly_its_messages_fields(name):
    ours, theirs = CHECK.fields(name)
    assert ours == theirs


@pytest.mark.parametrize("name", NAMES)
def test_each_oneof_has_its_members(name):
    ours, theirs = CHECK.oneofs(name)
    assert ours == theirs


def test_the_frames_members_are_numbered_as_the_dataclass_orders_them():
    numbers = {f["name"]: f["number"] for f in CHECK.messages["Frame"]["field"]}
    assert [numbers[name] for name in Frame.MEMBERS.values()] == list(range(1, 20))


@pytest.mark.parametrize("typ", sorted(GATEWAY_WIRE.schema.enums, key=lambda t: t.__name__),
                         ids=lambda t: t.__name__)
def test_each_enum_has_its_values_in_order(typ):
    names, numbers = CHECK.enum_values(typ)
    assert names == GATEWAY_WIRE.enum_names(typ)
    assert numbers == list(range(len(numbers)))


@pytest.mark.parametrize("name", NAMES)
def test_every_default_is_the_proto_zero_value(name):
    assert CHECK.not_zero_defaults(name) == []
