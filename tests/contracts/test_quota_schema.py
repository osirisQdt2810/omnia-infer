"""The quota leases' dataclasses against ``contracts/omnia/quota/v1/quota.proto`` (D10, D24),
by :class:`~tests.contracts.descriptor.DescriptorCheck`."""

from __future__ import annotations

import pytest

from omnia_infer.inference.serving.quota.terms import QUOTA_WIRE
from tests.contracts.descriptor import DescriptorCheck

CHECK = DescriptorCheck(QUOTA_WIRE, "contracts/omnia/quota/v1/quota.descriptor.json",
                        "omnia.quota.v1")
NAMES = sorted(QUOTA_WIRE.schema.messages)


def test_every_message_of_the_schema_is_a_dataclass_and_back():
    assert set(CHECK.messages) == set(QUOTA_WIRE.schema.messages)
    assert {CHECK.enum_name(t) for t in QUOTA_WIRE.schema.enums} == set(CHECK.enums)
    assert CHECK.methods() == ["Lease"]


@pytest.mark.parametrize("name", NAMES)
def test_each_dataclass_has_exactly_its_messages_fields(name):
    ours, theirs = CHECK.fields(name)
    assert ours == theirs


@pytest.mark.parametrize("typ", sorted(QUOTA_WIRE.schema.enums, key=lambda t: t.__name__),
                         ids=lambda t: t.__name__)
def test_each_enum_has_its_values_in_order(typ):
    names, numbers = CHECK.enum_values(typ)
    assert names == QUOTA_WIRE.enum_names(typ)
    assert numbers == list(range(len(numbers)))


@pytest.mark.parametrize("name", NAMES)
def test_every_default_is_the_proto_zero_value(name):
    assert CHECK.not_zero_defaults(name) == []
