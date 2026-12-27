"""The KV events' dataclasses against ``contracts/omnia/kv/v1/kv.proto`` (D10, D25), by
:class:`~tests.contracts.descriptor.DescriptorCheck`."""

from __future__ import annotations

import pytest

from omnia_infer.inference.engines.kv.events import KV_WIRE
from tests.contracts.descriptor import DescriptorCheck

CHECK = DescriptorCheck(KV_WIRE, "contracts/omnia/kv/v1/kv.descriptor.json", "omnia.kv.v1")
NAMES = sorted(KV_WIRE.schema.messages)


def test_every_message_of_the_schema_is_a_dataclass_and_back():
    assert set(CHECK.messages) == set(KV_WIRE.schema.messages)
    assert {CHECK.enum_name(t) for t in KV_WIRE.schema.enums} == set(CHECK.enums)
    assert CHECK.methods() == ["Publish"]


@pytest.mark.parametrize("name", NAMES)
def test_each_dataclass_has_exactly_its_messages_fields(name):
    ours, theirs = CHECK.fields(name)
    assert ours == theirs


@pytest.mark.parametrize("name", NAMES)
def test_each_oneof_has_its_members(name):
    ours, theirs = CHECK.oneofs(name)
    assert ours == theirs


@pytest.mark.parametrize("typ", sorted(KV_WIRE.schema.enums, key=lambda t: t.__name__),
                         ids=lambda t: t.__name__)
def test_each_enum_has_its_values_in_order(typ):
    names, numbers = CHECK.enum_values(typ)
    assert names == KV_WIRE.enum_names(typ)
    assert numbers == list(range(len(numbers)))


@pytest.mark.parametrize("name", NAMES)
def test_every_default_is_the_proto_zero_value(name):
    assert CHECK.not_zero_defaults(name) == []
