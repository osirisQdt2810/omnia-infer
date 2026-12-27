"""Property tests of the quota ledger (seeded, 500 cases each, as 0.15's): one exact gate never
admits more than a bucket allows and refuses only when it is empty; any number of remote gates
on one ledger together never over-admit, and admit nearly all they may; concurrency slots never
exceed ``concurrent`` across gateways."""

from __future__ import annotations

import random

import pytest

from omnia_infer.core.home.tenants import TenancySettings, TenantPolicy
from omnia_infer.inference.serving.ledger import QuotaLedger
from omnia_infer.inference.serving.quota.gate import QuotaGate
from omnia_infer.inference.serving.quota.source import OverQuota, QuotaSource

CASES = 500


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Remote(QuotaSource):
    def __init__(self, ledger: QuotaLedger) -> None:
        self.ledger = ledger

    async def lease(self, request):
        return self.ledger.lease_now(request, exact=False)


def _now(coroutine):
    """Run a coroutine that never truly awaits (every source here answers at once)."""
    try:
        coroutine.send(None)
    except StopIteration as done:
        return done.value
    raise AssertionError("it awaited")


def _admit(gate: QuotaGate):
    try:
        return _now(gate.admit("a", "m"))
    except OverQuota:
        return None


def _ledger(clock, **policy) -> QuotaLedger:
    return QuotaLedger(TenancySettings(TenantPolicy(**policy)), monotonic=clock,
                       wall=lambda: 86400 * 20000.0)


@pytest.mark.parametrize("seed", range(CASES))
def test_an_exact_gate_never_admits_more_than_the_bucket_allows(seed):
    rng = random.Random(seed)
    rpm = rng.choice((6, 30, 60, 600))
    clock = Clock()
    ledger = _ledger(clock, requests_per_minute=rpm)
    gate = QuotaGate(ledger, clock=clock)
    admitted = []  # the time of each admission
    start = clock.now
    for _ in range(rng.randrange(5, 60)):
        clock.now += rng.choice((0.0, 0.1, 1.0, 5.0))
        for _ in range(rng.randrange(0, 15)):
            left = ledger.view("a")["requests_left"]
            admission = _admit(gate)
            if admission is None:
                assert left < 1, "refused with a whole request left in the bucket"
            else:
                admitted.append(clock.now)
                admission.end(None)
    rate = rpm / 60.0
    times = [start, *sorted(set(admitted))]
    for i, t0 in enumerate(times):
        for t1 in times[i:]:
            within = sum(1 for t in admitted if t0 <= t <= t1)
            assert within <= rpm + rate * (t1 - t0) + 1e-9


@pytest.mark.parametrize("seed", range(CASES))
def test_remote_gates_together_never_over_admit_and_admit_nearly_all(seed):
    rng = random.Random(seed)
    rpm = rng.choice((60, 120, 600))
    clock = Clock()
    ledger = _ledger(clock, requests_per_minute=rpm)
    gates = [QuotaGate(Remote(ledger), gateway_id=f"g{i}", clock=clock)
             for i in range(rng.randrange(2, 5))]
    total, seconds = 0, 0
    for _ in range(rng.randrange(3, 40)):
        step = rng.choice((1, 2))
        clock.now += step
        seconds += step
        for gate in rng.sample(gates, len(gates)):
            while (admission := _admit(gate)) is not None:
                total += 1
                admission.end(None)
            if rng.random() < 0.3:
                _now(gate.flush())
    bound = rpm + rpm // 60 * seconds
    chunk = -(-rpm // 20)
    assert total <= bound
    assert total >= bound - len(gates) * chunk


@pytest.mark.parametrize("seed", range(CASES))
def test_slots_never_exceed_concurrent_across_gateways(seed):
    rng = random.Random(seed)
    concurrent = rng.randrange(1, 6)
    clock = Clock()
    ledger = _ledger(clock, concurrent=concurrent)
    gates = [QuotaGate(Remote(ledger), gateway_id=f"g{i}", clock=clock)
             for i in range(rng.randrange(2, 5))]
    running: list = []
    for _ in range(rng.randrange(10, 80)):
        step = rng.choice((0.0, 0.5, 1.0))
        clock.now += step
        if step:  # a live gate flushes every second (QuotaGate.run), well within the ttl
            for gate in gates:
                _now(gate.flush())
        roll = rng.random()
        if roll < 0.6:
            admission = _admit(rng.choice(gates))
            if admission is not None:
                running.append(admission)
        elif running:
            running.pop(rng.randrange(len(running))).end(None)
        assert ledger.view("a")["slots_held"] <= concurrent
        assert sum(sum(g.in_flight().values()) for g in gates) <= concurrent
