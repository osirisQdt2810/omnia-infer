"""The quota leases' conformance vectors (D16, D24), ``contracts/conformance/quota/v1/``: one
canonical encoding per message (``messages/``), inputs a reader must accept and what they read
as (``tolerant/``), and inputs it must refuse (``invalid/``).

``messages/`` are golden files: regenerate them with ``OMNIA_INFER_UPDATE_GOLDEN=1`` and review
the diff (a change there is a change of the wire)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from omnia_infer.core.contracts.quota.terms import (
    QUOTA_WIRE,
    Grant,
    LeaseReply,
    LeaseRequest,
    Limit,
    Priority,
    Spent,
    TenantLease,
    TenantTerms,
)
from omnia_infer.core.contracts.wire import WireError

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "quota" / "v1"
UPDATE = os.environ.get("OMNIA_INFER_UPDATE_GOLDEN") == "1"

TERMS = TenantTerms("team-a", 2.0, Priority.HIGH, ("qwen*", "whisper-small"),
                    (Limit.REQUESTS_PER_MINUTE, Limit.CONCURRENT))
SPENT = Spent(4, 1, 1200, 300, 25)
LEASE = TenantLease("team-a", 1, 1, 1, 2, SPENT, 3, 40)
GRANT = Grant("team-a", TERMS, 6, 50, 1, Limit.CONCURRENT, 1)

#: One canonical instance of each message: what ``messages/<Message>.json`` encodes.
CANONICAL = {
    "TenantTerms": TERMS,
    "Spent": SPENT,
    "TenantLease": LEASE,
    "LeaseRequest": LeaseRequest("gw-1", 1073741829, (LEASE, TenantLease("team-b"))),
    "Grant": GRANT,
    "LeaseReply": LeaseReply(536870917, 10.0, (GRANT, Grant("team-b", TenantTerms("team-b")))),
}


def _text(data) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def _vectors(folder: str) -> list[Path]:
    return sorted((VECTORS / folder).glob("*.json"))


def test_every_message_has_a_canonical_instance():
    assert set(CANONICAL) == set(QUOTA_WIRE.schema.messages)
    assert {type(v) for v in CANONICAL.values()} == set(QUOTA_WIRE.schema.messages.values())


@pytest.mark.parametrize("name", sorted(CANONICAL))
def test_each_message_encodes_to_its_golden_file(name):
    path = VECTORS / "messages" / f"{name}.json"
    encoded = _text(QUOTA_WIRE.encode(CANONICAL[name]))
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == encoded


@pytest.mark.parametrize("name", sorted(CANONICAL))
def test_each_golden_file_decodes_to_its_instance(name):
    data = json.loads((VECTORS / "messages" / f"{name}.json").read_text(encoding="utf-8"))
    assert QUOTA_WIRE.decode(QUOTA_WIRE.schema.messages[name], data) == CANONICAL[name]


def test_there_are_tolerant_and_invalid_vectors():
    assert len(_vectors("tolerant")) >= 5 and len(_vectors("invalid")) >= 4


@pytest.mark.parametrize("path", _vectors("tolerant"), ids=lambda p: p.stem)
def test_each_tolerant_input_reads_as_expected(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    read = QUOTA_WIRE.decode(QUOTA_WIRE.schema.messages[vector["message"]], vector["input"])
    assert QUOTA_WIRE.encode(read) == vector["expected"]


@pytest.mark.parametrize("path", _vectors("invalid"), ids=lambda p: p.stem)
def test_each_invalid_input_is_refused(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(WireError):
        QUOTA_WIRE.decode(QUOTA_WIRE.schema.messages[vector["message"]], vector["input"])
