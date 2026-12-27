"""``AdmissionBroker``'s property over seeded random interleavings (500 cases): several simulated
gateway workers' admits, releases, streams, cancels and losses, with random tenants and weights,
give exactly the decisions and refusals one process gives fed the same global order (its own
``WorkerPool`` admission, a send's outcome settled as ``Worker.send`` and the relay settle it).
After every step both sides hold the same counts: per replica in flight at most its sequence
limit, waiting at most its depth, the streams still relayed, and in a fair room the same virtual
time and free slots (the SFQ tags); once a worker is lost, only what the others hold."""

from __future__ import annotations

import asyncio
import random

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.gateways.broker import AdmissionBroker
from omnia_infer.coordinator.model_manager import ModelManager
from omnia_infer.coordinator.replicas.pool import WorkerPool
from omnia_infer.core.contracts.admission.fairness import Flow
from omnia_infer.core.contracts.admission.refusals import Displaced, QueueFull
from omnia_infer.core.contracts.gateway.messages import (
    Admit,
    Admitted,
    FlowTerms,
    Outcome,
)
from omnia_infer.core.home.tables import RoutingSettings
from tests.fakes.managers import local_manager
from tests.helpers import FakeWorkers, fake_probe, gpu

pytestmark = pytest.mark.timeout(300)
CASES = 500
REF = ModelRef("m", Mode.GPU)
WORKERS = ("gw-0", "gw-1", "gw-2")
TENANTS = ("a", "b", "c")


async def _manager(tmp_path, replicas: int, limit: int, depth: int, fair: bool):
    manager = local_manager({"nvidia": fake_probe([gpu(i) for i in range(replicas)])},
                           max_gpus=replicas)
    pool = WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None,
                      max_concurrency=limit, max_replicas=replicas, fair_queues=fair,
                      routing=RoutingSettings() if replicas > 1 else None)
    manager.register(REF, "text", pool, "nvidia", "vllm")
    for _ in range(replicas):
        worker, queue = pool._new_replica()
        queue.depth = depth
        worker.begin(manager._place_for(manager._entries[REF]), pool.load_wait_seconds)
        await worker.started()
    return manager, pool


async def _settle() -> None:
    for _ in range(40):
        await asyncio.sleep(0)


class Oracle:
    """One process: each request admitted by the pool, its send held until the test ends it."""

    def __init__(self, manager: ModelManager, pool: WorkerPool) -> None:
        self.manager, self.pool = manager, pool
        self.decisions: dict[tuple[str, int], object] = {}
        self.sends: dict[tuple[str, int], asyncio.Future] = {}
        self.holds: dict[tuple[str, int], asyncio.Task] = {}
        self.streams: dict[tuple[str, int], object] = {}
        self.withdrawn: set[tuple[str, int]] = set()

    def admit(self, worker: str, call: int, flow) -> None:
        key = (worker, call)
        self.holds[key] = asyncio.ensure_future(self._hold(key, flow))

    async def _hold(self, key, flow) -> None:
        try:
            async with self.manager.admitted(REF, None, flow) as admission:
                if key in self.withdrawn:  # cancelled as its slot came (3.10 may not say so)
                    raise asyncio.CancelledError
                self.decisions[key] = self.pool.workers.index(admission.worker)
                send = self.sends[key] = asyncio.get_running_loop().create_future()
                outcome = await send
                if outcome is Outcome.STREAMING:  # as Worker.send, then _attempt, settle it
                    if admission.slot is not None:
                        admission.slot.keep()
                    admission.worker.streams += 1
                    self.streams[key] = admission.worker
        except (QueueFull, Displaced) as exc:
            self.decisions[key] = type(exc).__name__
        except asyncio.CancelledError:
            self.decisions[key] = "withdrawn"

    def release(self, key, outcome: Outcome) -> None:
        self.sends.pop(key).set_result(outcome)

    def end_stream(self, key) -> None:
        self.streams.pop(key).finish_stream()

    def cancel(self, key) -> None:
        self.withdrawn.add(key)
        self.holds[key].cancel()

    def lose(self, worker: str) -> None:
        """Its clients gone: a waiting request leaves, a send fails, a stream ends."""
        for key, hold in list(self.holds.items()):
            if key[0] == worker and key not in self.sends and not hold.done():
                self.withdrawn.add(key)
                hold.cancel()
        for key in [k for k in self.sends if k[0] == worker]:
            self.release(key, Outcome.FAILED)
        for key in [k for k in self.streams if k[0] == worker]:
            self.end_stream(key)


class Brokered:
    """The supervisor: each request admitted by the broker, its ticket released by the test."""

    def __init__(self, manager: ModelManager, pool: WorkerPool) -> None:
        self.broker, self.pool = AdmissionBroker(manager), pool
        self.decisions: dict[tuple[str, int], object] = {}
        self.tickets: dict[tuple[str, int], int] = {}
        self.streams: set[tuple[str, int]] = set()

    def admit(self, worker: str, call: int, flow) -> None:
        terms = FlowTerms.of(flow) if flow is not None else None
        asyncio.ensure_future(self._admit(worker, Admit(call, "m", "gpu", digest=None,
                                                         flow=terms)))

    async def _admit(self, worker: str, admit: Admit) -> None:
        answer = await self.broker.admit(worker, admit)
        key = (worker, admit.call)
        if isinstance(answer, Admitted):
            self.tickets[key] = answer.ticket
            self.decisions[key] = next(
                i for i, w in enumerate(self.pool.workers)
                if answer.key == f"{w.replica_id}/{w.generation}")
        else:
            self.decisions[key] = {"QUEUE_FULL": "QueueFull", "DISPLACED": "Displaced",
                                   "UNAVAILABLE": "withdrawn"}[answer.reason.name]

    def release(self, key, outcome: Outcome) -> None:
        self.broker.release(key[0], self.tickets.pop(key), outcome)
        if outcome is Outcome.STREAMING:
            self.streams.add(key)

    def end_stream(self, key, ticket: int) -> None:
        self.streams.discard(key)
        self.broker.stream_ended(key[0], ticket)

    def cancel(self, key) -> None:
        self.broker.cancel(key[0], key[1])

    def lose(self, worker: str) -> None:
        self.broker.forget(worker)
        for key in [k for k in self.tickets if k[0] == worker]:
            del self.tickets[key]
        self.streams = {k for k in self.streams if k[0] != worker}


def _state(pool: WorkerPool) -> list[tuple]:
    rows = []
    for worker, queue in zip(pool.workers, pool._queues, strict=True):
        assert queue.in_flight <= queue.max_concurrency
        assert queue.waiting <= queue.depth
        rows.append((queue.in_flight, queue.waiting, worker.streams, queue._streams,
                     queue._free if queue.fair else None,
                     round(queue._order._virtual, 9) if queue.fair else None))
    return rows


async def test_brokered_admission_decides_as_one_process(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    rng = random.Random(29)
    seen: dict[object, int] = {}
    for case in range(CASES):
        replicas, limit = rng.choice((1, 2)), rng.choice((1, 2))
        depth, fair = rng.choice((0, 1, 3, 3)), rng.random() < 0.6
        oracle = Oracle(*await _manager(tmp_path, replicas, limit, depth, fair))
        brokered = Brokered(*await _manager(tmp_path, replicas, limit, depth, fair))
        weights = {t: rng.choice((1.0, 2.0)) for t in TENANTS}
        calls = 0
        stream_tickets: dict[tuple[str, int], int] = {}
        for _step in range(rng.randint(5, 30)):
            granted = [k for k in brokered.tickets]
            pending = [k for k in oracle.holds if k not in oracle.decisions]
            ops = ["admit"] * 4 + ["release"] * (3 if granted else 0) \
                + ["end"] * (2 if brokered.streams else 0) + ["cancel"] * (1 if pending else 0) \
                + ["lose"]
            op = rng.choice(ops)
            if op == "admit":
                calls += 1
                worker, tenant = rng.choice(WORKERS), rng.choice(TENANTS)
                flow = Flow(tenant, weights[tenant], rng.choice((0, 1))) if fair else None
                oracle.admit(worker, calls, flow)
                brokered.admit(worker, calls, flow)
            elif op == "release":
                key = rng.choice(sorted(granted))
                outcome = rng.choice((Outcome.DONE, Outcome.STREAMING, Outcome.FAILED))
                if outcome is Outcome.STREAMING:
                    stream_tickets[key] = brokered.tickets[key]
                oracle.release(key, outcome)
                brokered.release(key, outcome)
            elif op == "end":
                key = rng.choice(sorted(brokered.streams))
                oracle.end_stream(key)
                brokered.end_stream(key, stream_tickets.pop(key))
            elif op == "cancel":
                key = rng.choice(sorted(pending))
                oracle.cancel(key)
                brokered.cancel(key)
            else:
                worker = rng.choice(WORKERS)
                oracle.lose(worker)
                brokered.lose(worker)
                for key in [k for k in stream_tickets if k[0] == worker]:
                    del stream_tickets[key]
            await _settle()
            assert brokered.decisions == oracle.decisions, case
            assert _state(brokered.pool) == _state(oracle.pool), case
        for worker in WORKERS:  # everyone leaves: nothing is held anywhere
            oracle.lose(worker)
            brokered.lose(worker)
        await _settle()
        assert brokered.broker.held() == 0
        assert _state(brokered.pool) == _state(oracle.pool)
        assert all(row[:4] == (0, 0, 0, 0) for row in _state(brokered.pool)), case
        for decision in brokered.decisions.values():
            seen[decision] = seen.get(decision, 0) + 1
    # Not vacuous: grants to either replica, and every kind of refusal, many times over.
    assert all(seen.get(kind, 0) > 50 for kind in (0, 1, "QueueFull", "Displaced",
                                                   "withdrawn")), seen
