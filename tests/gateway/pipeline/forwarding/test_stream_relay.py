"""``StreamRelay``: every chunk reaches the client and the usage tap; the replica is told and the
tap closed however the stream ends (completed, the engine gone, the client gone)."""

from __future__ import annotations

import httpx
import pytest

from omnia_infer.gateway.pipeline.forwarding.stream_relay import StreamRelay
from omnia_infer.gateway.pipeline.inference import Forwarded


class Upstream:
    def __init__(self, chunks, error=None):
        self.chunks = chunks
        self.error = error
        self.closed = False

    async def aiter_raw(self):
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error

    async def aclose(self):
        self.closed = True


class Replica:
    def __init__(self):
        self.finished = 0

    def finish_stream(self):
        self.finished += 1


class Tap:
    def __init__(self):
        self.fed, self.closed = [], 0

    def feed(self, chunk):
        self.fed.append(chunk)

    def close(self):
        self.closed += 1


async def test_a_completed_stream_feeds_and_closes_the_tap():
    upstream, replica, tap = Upstream([b"data: 1\n\n", b"data: 2\n\n"]), Replica(), Tap()
    got = [c async for c in StreamRelay.chunks(Forwarded(upstream, replica, tap))]
    assert got == tap.fed == [b"data: 1\n\n", b"data: 2\n\n"]
    assert upstream.closed and replica.finished == 1 and tap.closed == 1


async def test_the_engine_gone_mid_stream_still_closes_everything():
    upstream, replica, tap = Upstream([b"a"], httpx.ReadError("gone")), Replica(), Tap()
    assert [c async for c in StreamRelay.chunks(Forwarded(upstream, replica, tap))] == [b"a"]
    assert upstream.closed and replica.finished == 1 and tap.closed == 1


async def test_a_client_gone_closes_the_tap_with_what_it_saw():
    upstream, replica, tap = Upstream([b"a", b"b", b"c"]), Replica(), Tap()
    relay = StreamRelay.chunks(Forwarded(upstream, replica, tap))
    assert await relay.__anext__() == b"a"
    await relay.aclose()  # what Starlette does when the client goes away
    assert tap.fed == [b"a"] and tap.closed == 1 and replica.finished == 1


async def test_without_a_tap_it_relays_as_before():
    upstream, replica = Upstream([b"x"]), Replica()
    assert [c async for c in StreamRelay.chunks(Forwarded(upstream, replica))] == [b"x"]
    assert replica.finished == 1


@pytest.mark.parametrize("chunks", [[], [b""]])
async def test_an_empty_stream_closes_too(chunks):
    tap = Tap()
    _ = [c async for c in StreamRelay.chunks(Forwarded(Upstream(chunks), Replica(), tap))]
    assert tap.closed == 1


async def test_a_relay_never_started_still_ends_once_collected():
    """Its client gone before the first chunk: Starlette never starts the relay. Under tenancy
    the stream still ends (the replica told, the tap closed, the reply closed) when the relay is
    collected; once only."""
    import asyncio
    import gc

    upstream, replica, tap = Upstream([b"a"]), Replica(), Tap()
    relay = StreamRelay.chunks(Forwarded(upstream, replica, tap))
    del relay
    gc.collect()
    await asyncio.sleep(0)
    assert replica.finished == 1 and tap.closed == 1 and upstream.closed
    gc.collect()
    assert replica.finished == 1


async def test_a_finished_relay_is_not_ended_again_when_collected():
    import gc

    upstream, replica, tap = Upstream([b"a"]), Replica(), Tap()
    relay = StreamRelay.chunks(Forwarded(upstream, replica, tap))
    assert [c async for c in relay] == [b"a"]
    del relay
    gc.collect()
    assert replica.finished == 1 and tap.closed == 1
