"""``set_within``: an event waited for, and a cancellation that is never lost."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.agent.waiting import set_within


async def test_it_says_whether_the_event_came():
    event = asyncio.Event()
    assert not await set_within(event, 0.01)
    asyncio.get_running_loop().call_later(0.01, event.set)
    assert await set_within(event, 5.0)
    assert await set_within(event, 0.0), "it was set already"


@pytest.mark.parametrize("turns", range(5))
async def test_a_cancellation_that_comes_with_the_event_ends_the_loop(turns):
    event = asyncio.Event()

    async def until_cancelled():
        while True:
            await set_within(event, 5.0)
            event.clear()

    loop = asyncio.ensure_future(until_cancelled())
    await asyncio.sleep(0.01)
    event.set()
    for _turn in range(turns):
        await asyncio.sleep(0)
    loop.cancel()
    done, _pending = await asyncio.wait({loop}, timeout=1.0)
    assert done and loop.cancelled()
