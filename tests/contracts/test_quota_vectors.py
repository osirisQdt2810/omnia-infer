"""The quota ledger's answers are a contract (D24): ``contracts/conformance/quota/v1/scenarios/``
pins, call by call, what a ledger grants, refuses and when to come back, over a fake clock. Any
ledger must reproduce them exactly; this is the Python one's run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnia_infer.coordinator.quota.ledger import QuotaLedger
from omnia_infer.core.contracts.quota.terms import QUOTA_WIRE, LeaseReply, LeaseRequest, Limit
from omnia_infer.core.home.tables.tenants import TenancySettings, TenantPolicy

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "quota" / "v1"
SCENARIOS = sorted((VECTORS / "scenarios").glob("*.jsonl"))


def _policy(raw: dict) -> dict:
    return {k: tuple(v) if k == "models" else v for k, v in raw.items()}


def settings_of(raw: dict) -> TenancySettings:
    """A scenario's ``settings``: each tenant's keys laid over the defaults."""
    defaults = _policy(raw.get("defaults", {}))
    return TenancySettings(TenantPolicy(**defaults),
                           {name: TenantPolicy(**{**defaults, **_policy(own)})
                            for name, own in raw.get("tenants", {}).items()})


def test_the_scenarios_cover_every_limit_and_both_kinds_of_lease():
    shorts, kinds = set(), set()
    for path in SCENARIOS:
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            step = json.loads(line)
            if "expect" in step:
                kinds.add(step["exact"])
                shorts |= {g.get("short_of") for g in step["expect"].get("grants", [])}
    assert {f"LIMIT_{limit.name}" for limit in Limit if limit.value} <= shorts
    assert kinds == {True, False}


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_each_scenario_replays_exactly(path):
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    header, steps = lines[0], lines[1:]
    clock = {"at": 0.0}
    ledger = QuotaLedger(settings_of(header["settings"]), epoch=header["epoch"],
                         monotonic=lambda: clock["at"], wall=lambda: header["wall"] + clock["at"])
    for number, step in enumerate(steps, start=2):
        clock["at"] = float(step["at"])
        if "update" in step:
            ledger.update(settings_of(step["update"]))
            continue
        request = QUOTA_WIRE.decode(LeaseRequest, step["lease"])
        reply = ledger.lease_now(request, exact=step["exact"])
        assert QUOTA_WIRE.encode(reply) == step["expect"], f"{path.name}:{number}"
        assert QUOTA_WIRE.decode(LeaseReply, step["expect"]) == reply
