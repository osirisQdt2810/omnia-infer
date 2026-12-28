"""The agent protocol's dataclasses against ``contracts/omnia/agent/v1/agent.proto`` (D10), by
:class:`~tests.contracts.descriptor.DescriptorCheck`; plus what only this protocol has: the
required launch fields and their redacted secrets."""

from __future__ import annotations

import dataclasses

import pytest

from omnia_infer.core.contracts.agent.protocol import AGENT_WIRE
from tests.contracts.descriptor import DescriptorCheck

CHECK = DescriptorCheck(AGENT_WIRE, "contracts/omnia/agent/v1/agent.descriptor.json",
                        "omnia.agent.v1")
NAMES = sorted(AGENT_WIRE.schema.messages)


def test_every_message_of_the_schema_is_a_dataclass_and_back():
    assert set(CHECK.messages) == set(AGENT_WIRE.schema.messages)
    assert {CHECK.enum_name(t) for t in AGENT_WIRE.schema.enums} == set(CHECK.enums)
    assert CHECK.methods() == ["Register", "Report", "PollCommands"]


@pytest.mark.parametrize("name", NAMES)
def test_each_dataclass_has_exactly_its_messages_fields(name):
    ours, theirs = CHECK.fields(name)
    assert ours == theirs


@pytest.mark.parametrize("name", NAMES)
def test_each_oneof_has_its_members(name):
    ours, theirs = CHECK.oneofs(name)
    assert ours == theirs


@pytest.mark.parametrize("typ", sorted(AGENT_WIRE.schema.enums, key=lambda t: t.__name__),
                         ids=lambda t: t.__name__)
def test_each_enum_has_its_values_in_order(typ):
    names, numbers = CHECK.enum_values(typ)
    assert names == AGENT_WIRE.enum_names(typ)
    assert numbers == list(range(len(numbers)))


@pytest.mark.parametrize("name", NAMES)
def test_every_default_is_the_proto_zero_value(name):
    assert CHECK.not_zero_defaults(name) == []


def test_the_required_fields_are_named_in_the_schema():
    names = {f["name"] for f in CHECK.messages["WorkerLaunch"]["field"]}
    assert set(AGENT_WIRE.schema.required[AGENT_WIRE.schema.messages["WorkerLaunch"]]) <= names


def test_the_launch_secrets_are_redacted_in_the_schema():
    fields = {f["name"]: f for f in CHECK.messages["WorkerLaunch"]["field"]}
    assert fields["argv"]["options"]["debugRedact"] and fields["env"]["options"]["debugRedact"]


def test_the_check_reports_a_drifted_field():
    @dataclasses.dataclass(frozen=True)
    class Drifted:
        epoch: int = 0
        lease_seconds: str = ""

    ours, theirs = CHECK.fields("Lease", Drifted)
    assert ours != theirs
