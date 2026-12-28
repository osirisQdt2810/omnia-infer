"""``RequestQueue``: N concurrent requests against a 1-slot queue serialize; request
N+depth+1 gets ``QueueFull``; a request waiting for its replica to load takes a place in the
same room, for at most its timeout (``LoadTimeout``)."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.coordinator.replicas.request_queue import RequestQueue
from omnia_infer.core.contracts.admission.refusals import LoadTimeout, QueueFull
from tests.coordinator.replicas.in_slot import in_slot


async def test_requests_against_a_one_slot_queue_serialize():
    queue = RequestQueue(max_concurrency=1)
    order = []

    async def one(name):
        async with in_slot(queue):
            order.append(f"{name}-start")
            await asyncio.sleep(0.01)
            order.append(f"{name}-end")

    await asyncio.gather(one("a"), one("b"), one("c"))
    # Never interleaved: each one's start and end are adjacent.
    assert order == ["a-start", "a-end", "b-start", "b-end", "c-start", "c-end"] or \
        all(order[i].endswith("start") and order[i + 1].endswith("end") and
            order[i].split("-")[0] == order[i + 1].split("-")[0]
            for i in range(0, len(order), 2))


async def test_two_models_cpu_and_gpu_run_in_parallel_different_queues():
    cpu_queue, gpu_queue = RequestQueue(max_concurrency=1), RequestQueue(max_concurrency=1)
    order = []

    async def cpu():
        async with in_slot(cpu_queue):
            order.append("cpu-start")
            await asyncio.sleep(0.02)
            order.append("cpu-end")

    async def gpu():
        async with in_slot(gpu_queue):
            order.append("gpu-start")
            await asyncio.sleep(0.02)
            order.append("gpu-end")

    await asyncio.gather(cpu(), gpu())
    # Interleaved (both started before either ended): they ran concurrently.
    assert order[:2] == ["cpu-start", "gpu-start"] or order[:2] == ["gpu-start", "cpu-start"]


async def test_request_past_depth_plus_concurrency_gets_queue_full():
    depth = 3
    queue = RequestQueue(max_concurrency=1, depth=depth, timeout_seconds=5.0)
    release = asyncio.Event()

    async def holder():
        async with in_slot(queue):
            await release.wait()

    async def waiter():
        async with in_slot(queue):
            pass

    held = asyncio.create_task(holder())
    await asyncio.sleep(0.01)  # let it acquire the slot
    waiters = [asyncio.create_task(waiter()) for _ in range(depth)]
    await asyncio.sleep(0.01)  # let them all reach the waiting room

    with pytest.raises(QueueFull, match="full"):
        async with in_slot(queue):
            pass

    release.set()
    await held
    await asyncio.gather(*waiters)


async def test_a_burst_on_free_slots_takes_them_and_never_waits():
    """Found live (0.18): before Python 3.12 ``wait_for`` ran the acquire as a task, so a
    burst counted itself as waiting and filled the room with every slot free: 40 at once on
    256 free slots refused 24."""
    queue = RequestQueue(max_concurrency=256, depth=16)
    release = asyncio.Event()
    waited = []

    async def one():
        async with in_slot(queue):
            waited.append(queue.waiting)
            await release.wait()

    burst = [asyncio.create_task(one()) for _ in range(40)]
    await asyncio.sleep(0.01)
    assert queue.in_flight == 40 and queue.waiting == 0 and set(waited) == {0}
    release.set()
    await asyncio.gather(*burst)  # none refused


async def test_a_timed_out_wait_raises_queue_full():
    queue = RequestQueue(max_concurrency=1, depth=4, timeout_seconds=0.02)
    release = asyncio.Event()

    async def holder():
        async with in_slot(queue):
            await release.wait()

    held = asyncio.create_task(holder())
    await asyncio.sleep(0.01)
    with pytest.raises(QueueFull, match="timed out"):
        async with in_slot(queue):
            pass
    release.set()
    await held


async def test_waiting_for_a_start_counts_toward_the_depth():
    queue = RequestQueue(max_concurrency=1, depth=1)
    started = asyncio.Event()
    waiting = asyncio.create_task(queue.wait_for_start(started.wait(), 5.0))
    await asyncio.sleep(0.01)
    with pytest.raises(QueueFull):
        async with in_slot(queue):
            pass
    assert queue.awaiting_start == 1 and queue.waiting == 0
    started.set()
    await waiting


async def test_a_start_longer_than_the_timeout_is_a_load_timeout():
    queue = RequestQueue()
    with pytest.raises(LoadTimeout, match="not loaded within"):
        await queue.wait_for_start(asyncio.Event().wait(), 0.02)
    async with in_slot(queue):  # its place in the room is given back
        pass


async def test_a_request_held_at_a_door_counts_toward_the_depth_only():
    queue = RequestQueue(max_concurrency=1, depth=1)
    door = asyncio.Event()
    held = asyncio.create_task(queue.wait_for_start(door.wait(), 5.0, held=True))
    await asyncio.sleep(0.01)
    assert queue.awaiting_start == 0
    with pytest.raises(QueueFull):
        await queue.wait_for_start(asyncio.Event().wait(), 5.0)
    door.set()
    await held
