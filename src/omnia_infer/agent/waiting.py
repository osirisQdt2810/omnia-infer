"""``set_within``: how a loop that runs until it is cancelled waits for an event."""

from __future__ import annotations

import asyncio


async def set_within(event: asyncio.Event, seconds: float) -> bool:
    """Whether ``event`` is set within ``seconds``. A cancellation ends it whatever comes in the
    same moment: before Python 3.12 ``asyncio.wait_for`` swallows one that comes with the event, and
    the loop goes on for ever."""
    waiting = asyncio.ensure_future(event.wait())
    try:
        await asyncio.wait({waiting}, timeout=seconds)
        return waiting.done()
    finally:
        waiting.cancel()
