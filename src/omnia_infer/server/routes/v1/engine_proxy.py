"""Passing a request on to the engine that serves it, and its reply back to the client."""

from __future__ import annotations

from typing import AsyncIterator

import httpx
from fastapi import Request, Response
from fastapi.responses import StreamingResponse

from omnia_infer.engines import Engine, EngineBusy
from omnia_infer.server.error_response import ErrorResponse
from omnia_infer.server.serving import ModelManager

#: Hop-by-hop headers a proxy must not copy through, plus the ones httpx sets itself.
_SKIP_HEADERS = {"host", "content-length", "connection", "transfer-encoding", "accept-encoding"}


class EngineProxy:
    """Forwards one request to an engine, through the manager that may have to start it."""

    def __init__(self, manager: ModelManager) -> None:
        self.manager = manager

    async def forward(self, engine: Engine, request: Request, body: bytes,
                      path: str) -> Response:
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _SKIP_HEADERS}
        # Our token is ours; the engine is not asked to verify it and must not see it.
        headers.pop("authorization", None)
        headers.pop("x-api-key", None)
        try:
            upstream = await self.manager.forward(engine, request.method, path, body, headers)
        except EngineBusy as exc:
            # 503 + Retry-After: the honest answer is "come back", not "something broke".
            return ErrorResponse(503, str(exc), "gpu_unavailable", {"Retry-After": "120"})
        except httpx.HTTPError as exc:
            # It started, then did not answer, or not in time: not the same thing to go and fix.
            return ErrorResponse(502, f"the local engine did not answer: {self._described(exc)}",
                                 "engine_error")
        except Exception as exc:  # noqa: BLE001 - one clear message, never a traceback
            return ErrorResponse(502, f"local engine failed to start: {self._described(exc)}",
                                 "engine_error")
        passthrough = {k: v for k, v in upstream.headers.items()
                       if k.lower() not in _SKIP_HEADERS}
        if "text/event-stream" in upstream.headers.get("content-type", ""):
            return StreamingResponse(self._relay(engine, upstream),
                                     status_code=upstream.status_code, headers=passthrough,
                                     media_type=upstream.headers.get("content-type"))
        return Response(content=engine.clarified(upstream.status_code, upstream.content),
                        status_code=upstream.status_code, headers=passthrough)

    @staticmethod
    async def _relay(engine: Engine, upstream: httpx.Response) -> AsyncIterator[bytes]:
        """A streamed reply, chunk by chunk as the engine sends it. The engine's response is
        closed when the stream ends, fails, or the client goes away (Starlette then cancels
        this), and the model's idle clock restarts from that moment."""
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        except httpx.HTTPError:
            return  # the engine went away mid-stream: the client sees the stream end
        finally:
            await upstream.aclose()
            engine.touch()

    @staticmethod
    def _described(exc: Exception) -> str:
        """The exception's message, or its type where it has none (httpx's timeouts have
        none)."""
        return str(exc) or type(exc).__name__
