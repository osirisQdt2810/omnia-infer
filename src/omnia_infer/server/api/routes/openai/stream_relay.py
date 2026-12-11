"""``StreamRelay``: an SSE reply passed on chunk by chunk, telling the worker when it ends."""

from __future__ import annotations

from typing import TYPE_CHECKING, AsyncIterator

import httpx

if TYPE_CHECKING:
    from omnia_infer.inference.serving.replicas.worker import Worker


class StreamRelay:
    @staticmethod
    async def chunks(upstream: httpx.Response, worker: "Worker") -> AsyncIterator[bytes]:
        """``upstream``'s body, chunk by chunk as it arrives; the reply counts in flight, and
        the model's idle clock restarts, only once the stream really ends (or the client goes
        away and Starlette cancels this), not when its headers arrived."""
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        except httpx.HTTPError:
            return  # the engine went away mid-stream: the client sees the stream end
        finally:
            await upstream.aclose()
            worker.finish_stream()
