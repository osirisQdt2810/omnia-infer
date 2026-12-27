"""Property tests of fair admission (D23; seeded, 500 cases each, as 0.15's): SFQ's fairness
bound, no starvation, a single tenant served exactly as the FIFO room serves it (the degenerate
case is today's behaviour), displacement that never hits its own tenant or a higher class and
never takes more than a share, and no slot left idle while a ticket waits."""

from __future__ import annotations

import asyncio
import random

import pytest

from omnia_infer.coordinator.replicas.fairness import FairOrder, FairShare, Place
from omnia_infer.coordinator.replicas.request_queue import RequestQueue
from omnia_infer.core.contracts.admission.flow import Flow
from omnia_infer.core.contracts.admission.refusals import QueueFull
from tests.coordinator.replicas.in_slot import in_slot

CASES = 500


@pytest.mark.parametrize("seed", range(CASES))
def test_two_backlogged_tenants_share_within_the_sfq_bound(seed):
    rng = random.Random(seed)
    flows = [Flow(f"t{i}", rng.choice((0.5, 1.0, 2.0, 3.0))) for i in range(rng.randrange(2, 5))]
    order = FairOrder()
    waiting = {f.tenant: 0 for f in flows}
    for flow in flows:
        for _ in range(rng.randrange(1, 4)):
            order.arrive(flow)
            waiting[flow.tenant] += 1
    served: list[tuple[str, frozenset]] = []  # who was served, and who was backlogged then
    for _ in range(rng.randrange(20, 80)):
        for flow in flows:
            if rng.random() < 0.5:
                order.arrive(flow)
                waiting[flow.tenant] += 1
        backlogged = frozenset(t for t, n in waiting.items() if n)
        if not backlogged:
            continue
        ticket = order.next()
        waiting[ticket.flow.tenant] -= 1
        served.append((ticket.flow.tenant, backlogged))
    weight = {f.tenant: f.weight for f in flows}
    for i, j in ((a.tenant, b.tenant) for a in flows for b in flows if a.tenant < b.tenant):
        for start in range(len(served)):
            counts = {i: 0, j: 0}
            for tenant, backlogged in served[start:]:
                if i not in backlogged or j not in backlogged:
                    break
                if tenant in counts:
                    counts[tenant] += 1
                gap = abs(counts[i] / weight[i] - counts[j] / weight[j])
                assert gap <= 1 / weight[i] + 1 / weight[j] + 1e-9


@pytest.mark.parametrize("seed", range(CASES))
def test_a_fresh_tenant_is_served_within_one_turn_of_every_backlogged_tenant(seed):
    rng = random.Random(seed)
    flows = [Flow(f"t{i}", rng.choice((0.5, 1.0, 2.0))) for i in range(rng.randrange(1, 6))]
    order = FairOrder()
    for _ in range(rng.randrange(0, 40)):
        if rng.random() < 0.6 or not len(order):
            order.arrive(rng.choice(flows))
        else:
            order.next()
    others = {t.flow.tenant for t in order._live}
    fresh = order.arrive(Flow("fresh", rng.choice((0.5, 1.0, 2.0))))
    grants = 0
    while True:
        if rng.random() < 0.5:
            order.arrive(rng.choice(flows))
        grants += 1
        if order.next() is fresh:
            break
    assert grants <= len(others) + 1


async def _settle() -> None:
    for _ in range(4):
        await asyncio.sleep(0)


async def _script(queue: RequestQueue, ops: list[tuple[str, int]], flows) -> list[int]:
    """Run ``ops`` against ``queue``: the order requests got their slots in."""
    granted: list[int] = []
    releases: dict[int, asyncio.Event] = {}
    tasks: dict[int, asyncio.Task] = {}

    async def request(i: int) -> None:
        async with in_slot(queue, flows(i)):
            granted.append(i)
            await releases[i].wait()

    for op, i in ops:
        if op == "arrive":
            releases[i] = asyncio.Event()
            tasks[i] = asyncio.create_task(request(i))
        elif op == "cancel" and i in tasks:
            tasks[i].cancel()
        elif op == "release":
            running = [g for g in granted if not releases[g].is_set()]
            if running:
                releases[running[0]].set()
        await _settle()
    for event in releases.values():
        event.set()
    await asyncio.gather(*tasks.values(), return_exceptions=True)
    return granted


def _ops(rng: random.Random) -> list[tuple[str, int]]:
    ops, arrived = [], 0
    for _ in range(rng.randrange(5, 60)):
        roll = rng.random()
        if roll < 0.5:
            ops.append(("arrive", arrived))
            arrived += 1
        elif roll < 0.65 and arrived:
            ops.append(("cancel", rng.randrange(arrived)))
        else:
            ops.append(("release", 0))
    return ops


@pytest.mark.parametrize("seed", range(CASES))
async def test_one_tenant_is_served_exactly_as_the_fifo_room_serves_it(seed):
    rng = random.Random(seed)
    ops, concurrency = _ops(rng), rng.randrange(1, 4)
    fifo = await _script(RequestQueue(concurrency, depth=64), ops, lambda i: None)
    fair = await _script(RequestQueue(concurrency, depth=64, fair=True), ops,
                         lambda i: Flow("only"))
    assert fair == fifo


@pytest.mark.parametrize("seed", range(CASES))
def test_displacement_never_hits_its_own_tenant_or_a_higher_class(seed):
    rng = random.Random(seed)
    tenants = [Flow(f"t{i}", rng.choice((0.5, 1.0, 2.0)), rng.randrange(3)) for i in range(4)]
    depth = rng.randrange(1, 12)
    places = [Place(rng.choice(tenants), seq) for seq in range(depth)]
    arriving = rng.choice([*tenants, Flow("new", rng.choice((0.5, 1.0, 4.0)),
                                          rng.randrange(3))])
    victim = FairShare.victim(arriving, places, depth)
    if victim is None:
        return
    assert victim.flow.tenant != arriving.tenant
    assert victim.flow.rank >= arriving.rank
    if victim.flow.rank == arriving.rank:
        same = [p for p in places if p.flow.rank == arriving.rank]
        weights = {p.flow.tenant: p.flow.weight for p in same}
        weights[arriving.tenant] = arriving.weight
        held = sum(1 for p in same if p.flow.tenant == arriving.tenant)
        assert held + 1 <= depth * arriving.weight / sum(weights.values()) + 1e-9
        assert victim.seq == max(p.seq for p in same if p.flow.tenant == victim.flow.tenant)


@pytest.mark.parametrize("seed", range(CASES))
async def test_no_slot_is_idle_while_a_ticket_waits(seed):
    rng = random.Random(seed)
    concurrency = rng.randrange(1, 4)
    queue = RequestQueue(concurrency, depth=rng.randrange(2, 10), fair=True)
    flows = [Flow(f"t{i}", rng.choice((0.5, 1.0, 2.0)), rng.randrange(3)) for i in range(3)]
    holds: list[asyncio.Event] = []
    tasks = []
    streams = []

    async def request(flow: Flow, hold: asyncio.Event) -> None:
        try:
            async with in_slot(queue, flow) as slot:
                await hold.wait()
                if rng.random() < 0.3:
                    slot.keep()  # a stream: its slot held until it ends
                    streams.append(1)
        except QueueFull:
            pass

    for _ in range(rng.randrange(5, 50)):
        roll = rng.random()
        if roll < 0.55:
            hold = asyncio.Event()
            holds.append(hold)
            tasks.append(asyncio.create_task(request(rng.choice(flows), hold)))
        elif roll < 0.65 and tasks:
            rng.choice(tasks).cancel()
        elif holds and rng.random() < 0.7:
            holds.pop(rng.randrange(len(holds))).set()
        elif streams:
            streams.pop()
            queue.end_stream()
        await _settle()
        assert not (queue._free > 0 and len(queue._order) > 0)
        assert queue._free + queue.in_flight + queue._streams == concurrency
        assert queue.waiting == len(queue._order) <= queue.depth
    for hold in holds:
        hold.set()
    while not all(task.done() for task in tasks) or queue._streams:
        if streams:
            streams.pop()
        queue.end_stream()  # every stream ends, sooner or later
        await _settle()
    assert queue._free == concurrency and queue.waiting == 0
