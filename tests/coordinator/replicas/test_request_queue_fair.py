"""A fair ``RequestQueue`` (D23): slots go out by tag across tenants; a newcomer may displace
a place (``Displaced`` in its owner); a start waiter evicted leaves the start alone; a waiter
cancelled after its slot was handed over passes it on; ``full_for`` is ``full`` unless a
newcomer may displace someone."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.coordinator.replicas.request_queue import RequestQueue
from omnia_infer.core.contracts.admission.flow import Flow
from omnia_infer.core.contracts.admission.refusals import Displaced, LoadTimeout, QueueFull
from tests.coordinator.replicas.in_slot import in_slot

A, B, C = Flow("a"), Flow("b"), Flow("c")


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def test_slots_go_out_by_tag_across_tenants():
    queue = RequestQueue(max_concurrency=1, depth=16, fair=True)
    order = []
    gate = asyncio.Event()

    async def one(flow, name):
        async with in_slot(queue, flow):
            order.append(name)
            await gate.wait()

    holder = asyncio.create_task(one(A, "a0"))
    await _settle()
    tasks = [asyncio.create_task(one(flow, name)) for flow, name in
             ((A, "a1"), (A, "a2"), (A, "a3"), (B, "b1"), (B, "b2"))]
    await _settle()
    assert queue.waiting == 5 and queue.in_flight == 1
    gate.set()
    await asyncio.gather(holder, *tasks)
    assert order == ["a0", "b1", "a1", "b2", "a2", "a3"]
    assert queue.in_flight == 0 and queue.waiting == 0


async def test_a_full_room_displaces_the_tenant_most_over_its_share():
    queue = RequestQueue(max_concurrency=1, depth=3, fair=True)
    release = asyncio.Event()

    async def one(flow):
        async with in_slot(queue, flow):
            await release.wait()

    running = asyncio.create_task(one(A))
    await _settle()
    waiting = [asyncio.create_task(one(A)) for _ in range(3)]
    await _settle()
    assert queue.full and queue.full_for(A) and not queue.full_for(B)
    newcomer = asyncio.create_task(one(B))
    await _settle()
    with pytest.raises(Displaced):
        await waiting[2]
    assert queue.waiting == 3
    release.set()
    await asyncio.gather(running, newcomer, *waiting[:2])


async def test_a_full_room_with_nobody_over_its_share_refuses():
    queue = RequestQueue(max_concurrency=1, depth=2, fair=True)
    release = asyncio.Event()

    async def one(flow):
        async with in_slot(queue, flow):
            await release.wait()

    tasks = [asyncio.create_task(one(f)) for f in (A, A, B)]
    await _settle()
    with pytest.raises(QueueFull) as refused:
        async with in_slot(queue, C):
            pass
    assert not isinstance(refused.value, Displaced)
    release.set()
    await asyncio.gather(*tasks)


async def test_a_start_waiter_displaced_leaves_the_start_running():
    queue = RequestQueue(max_concurrency=1, depth=1, fair=True)
    start = asyncio.get_running_loop().create_future()

    async def started():
        await asyncio.shield(start)

    low = asyncio.create_task(queue.wait_for_start(started(), 5.0, flow=Flow("l", rank=2)))
    await _settle()
    assert queue.awaiting_start == 1
    high = asyncio.create_task(queue.wait_for_start(started(), 5.0, flow=Flow("h", rank=0)))
    await _settle()
    with pytest.raises(Displaced):
        await low
    assert not start.done() and queue.awaiting_start == 1
    start.set_result(None)
    await high
    assert queue.awaiting_start == 0


async def test_a_start_wait_times_out_or_fails_as_before():
    queue = RequestQueue(fair=True)
    with pytest.raises(LoadTimeout):
        await queue.wait_for_start(asyncio.sleep(10), 0.01, flow=A)

    async def fails():
        raise RuntimeError("no start")

    with pytest.raises(RuntimeError, match="no start"):
        await queue.wait_for_start(fails(), 1.0, held=True)
    assert (queue.awaiting_start, queue.held) == (0, 0)


async def test_a_waiter_cancelled_after_its_slot_was_handed_over_passes_it_on():
    queue = RequestQueue(max_concurrency=1, fair=True)
    seen = []

    async def waiter(flow):
        async with in_slot(queue, flow):
            seen.append(flow.tenant)

    holder = in_slot(queue, A)
    await holder.__aenter__()
    cancelled = asyncio.create_task(waiter(B))
    later = asyncio.create_task(waiter(C))
    await _settle()
    await holder.__aexit__(None, None, None)  # the slot is handed to B ...
    cancelled.cancel()                         # ... which gives up before it runs
    await asyncio.gather(later, cancelled, return_exceptions=True)
    # Python 3.10's wait_for may still return the slot to a task cancelled once it was handed
    # over (B then runs); later ones raise in B, which passes the slot on. Either way C runs
    # and no slot is lost.
    assert seen in (["c"], ["b", "c"]) and queue.in_flight == 0 and queue.waiting == 0
    assert queue._free == 1
    async with in_slot(queue, A):
        assert queue.in_flight == 1


async def test_a_waiter_cancelled_before_its_turn_is_withdrawn_and_one_timing_out_too():
    queue = RequestQueue(max_concurrency=1, timeout_seconds=0.05, fair=True)
    release = asyncio.Event()

    async def hold():
        async with in_slot(queue, A):
            await release.wait()

    holder = asyncio.create_task(hold())
    await _settle()
    gone = asyncio.create_task(in_slot(queue, B).__aenter__())
    await _settle()
    gone.cancel()
    with pytest.raises(asyncio.CancelledError):
        await gone
    with pytest.raises(QueueFull, match="timed out"):
        async with in_slot(queue, C):
            pass
    assert len(queue._order) == 0 and queue.waiting == 0
    release.set()
    await holder
    assert queue._free == 1


async def test_full_for_is_full_unless_fair_with_a_flow():
    plain = RequestQueue(depth=0)
    assert plain.full_for(A) is plain.full is True
    fair = RequestQueue(depth=0, fair=True)
    assert fair.full_for(None) is True and fair.full_for(A) is True
    assert RequestQueue(fair=True).full_for(A) is False


async def test_a_kept_slot_is_held_by_its_stream_until_it_ends():
    queue = RequestQueue(max_concurrency=1, fair=True)
    async with in_slot(queue, A) as slot:
        slot.keep()  # the reply is a stream
    assert (queue.in_flight, queue._free, queue._streams) == (0, 0, 1)
    second = in_slot(queue, B)
    waiting = asyncio.create_task(second.__aenter__())
    await _settle()
    assert not waiting.done() and queue.waiting == 1
    queue.end_stream()
    await _settle()
    assert waiting.done() and queue.in_flight == 1 and queue._streams == 0
    await second.__aexit__(None, None, None)
    queue.end_stream()  # no stream left: nothing
    assert queue._free == 1 and queue.in_flight == 0


async def test_a_fifo_room_holds_no_slot_for_a_stream():
    queue = RequestQueue(max_concurrency=1)
    async with in_slot(queue) as slot:
        slot.keep()
    async with in_slot(queue):
        assert queue.in_flight == 1
    queue.end_stream()
    assert queue.in_flight == 0
