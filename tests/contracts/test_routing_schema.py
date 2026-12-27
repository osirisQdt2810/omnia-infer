"""The route table's dataclasses against ``contracts/omnia/routing/v1/routing.proto`` (D10, D20),
by :class:`~tests.contracts.descriptor.DescriptorCheck`."""

from __future__ import annotations

import pytest

from omnia_infer.inference.serving.routing.table.routes import ROUTING_WIRE
from tests.contracts.descriptor import DescriptorCheck

CHECK = DescriptorCheck(ROUTING_WIRE, "contracts/omnia/routing/v1/routing.descriptor.json",
                        "omnia.routing.v1")
NAMES = sorted(ROUTING_WIRE.schema.messages)


def test_every_message_of_the_schema_is_a_dataclass_and_back():
    assert set(CHECK.messages) == set(ROUTING_WIRE.schema.messages)
    assert {CHECK.enum_name(t) for t in ROUTING_WIRE.schema.enums} == set(CHECK.enums)
    assert CHECK.methods() == ["Watch"]


@pytest.mark.parametrize("name", NAMES)
def test_each_dataclass_has_exactly_its_messages_fields(name):
    ours, theirs = CHECK.fields(name)
    assert ours == theirs


@pytest.mark.parametrize("typ", sorted(ROUTING_WIRE.schema.enums, key=lambda t: t.__name__),
                         ids=lambda t: t.__name__)
def test_each_enum_has_its_values_in_order(typ):
    names, numbers = CHECK.enum_values(typ)
    assert names == ROUTING_WIRE.enum_names(typ)
    assert numbers == list(range(len(numbers)))


@pytest.mark.parametrize("name", NAMES)
def test_every_default_is_the_proto_zero_value(name):
    assert CHECK.not_zero_defaults(name) == []
