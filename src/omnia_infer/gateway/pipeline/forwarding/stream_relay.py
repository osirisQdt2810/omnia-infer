"""``StreamRelay``: an SSE reply passed on chunk by chunk, telling its replica when it ends, and
(under tenancy) its usage tap what it carried.

Under tenancy a stream's end also frees the slot it holds in its replica's fair waiting room and
charges what it used, so it must happen whatever becomes of the relay: when its client goes
away before the first chunk, Starlette never starts the relay and its ``finally`` never runs;
the end then happens when the relay is collected.
"""

from __future__ import annotations

import asyncio
import contextlib
import weakref
from typing import TYPE_CHECKING, AsyncIterator, ClassVar

import httpx

if TYPE_CHECKING:
    from omnia_infer.gateway.pipeline.inference import Forwarded


class _Ending:
    """A relayed stream's end, done once: the replica told (its ``ReplicaHandle``), the usage
    tap closed."""

    def __init__(self, forwarded: "Forwarded") -> None:
        self.forwarded = forwarded
        self.done = False

    def finish(self) -> None:
        if self.done:
            return
        self.done = True
        self.forwarded.replica.finish_stream()
        if self.forwarded.usage is not None:
            self.forwarded.usage.close()

    def abandoned(self) -> None:
        """The relay was collected without ending (never started): end it now, and close the
        engine's reply on the loop."""
        if self.done:
            return
        self.finish()
        with contextlib.suppress(RuntimeError):  # no loop running: closed when collected
            asyncio.get_running_loop().create_task(self.forwarded.response.aclose())


class StreamRelay:
    #: How a route that streams with ``"stream": true`` documents it (OpenAPI, 1.0): server-sent
    #: events beside its JSON reply.
    OPENAPI: ClassVar[dict] = {200: {"content": {"text/event-stream": {"schema": {
        "type": "string", "description": "Server-sent events, one chunk each, then "
                                         "\"data: [DONE]\" (with \"stream\": true)"}}}}}

    @staticmethod
    def chunks(forwarded: "Forwarded") -> AsyncIterator[bytes]:
        """The reply's body, chunk by chunk as it arrives; the reply counts in flight, and the
        model's idle clock restarts, only once the stream really ends (or the client goes away
        and Starlette cancels this), not when its headers arrived. Its usage tap, if any, sees
        every chunk and is closed however the stream ends, so what it used is charged."""
        ending = _Ending(forwarded)
        relay = StreamRelay._relay(forwarded, ending)
        if forwarded.usage is not None:
            weakref.finalize(relay, ending.abandoned)
        return relay

    @staticmethod
    async def _relay(forwarded: "Forwarded", ending: _Ending) -> AsyncIterator[bytes]:
        upstream, tap = forwarded.response, forwarded.usage
        try:
            async for chunk in upstream.aiter_raw():
                if tap is not None:
                    tap.feed(chunk)
                yield chunk
        except httpx.HTTPError:
            return  # the engine went away mid-stream: the client sees the stream end
        finally:
            await upstream.aclose()
            ending.finish()
