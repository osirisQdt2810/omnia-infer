"""``Passthrough``: what the routes that reach a model do alike: a request goes on to it as it came,
and so does the reply."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Union

from fastapi import Response
from fastapi.responses import StreamingResponse

from omnia_infer.client.codec import Codec
from omnia_infer.core.errors import TooLarge
from omnia_infer.gateway.api.policy.limits import MAX_BODY_BYTES, CappedBody
from omnia_infer.gateway.pipeline.forwarding.stream_relay import StreamRelay
from omnia_infer.gateway.pipeline.inference import UpstreamCall

if TYPE_CHECKING:
    from fastapi import Request

    from omnia_infer.gateway.api.endpoint import Endpoint
    from omnia_infer.gateway.pipeline.inference import Forwarded, InferenceService


class Passthrough:
    def __init__(self, inference: "InferenceService") -> None:
        self._inference = inference

    async def reply(self, endpoint: "Endpoint", request: "Request", body: bytes, *,
                    streaming: bool = False, untyped: str = "application/json") -> Response:
        """The engine's reply to ``body``, a stream of events chunk by chunk (``streaming``: it may
        be one); ``untyped``: its content type where the engine names none."""
        return self._as_it_came(await self._send(endpoint, request, body, streaming), untyped)

    async def read(self, reply_type: type, endpoint: "Endpoint", request: "Request",
                   body: bytes) -> Union[Any, Response]:
        """The engine's reply as ``reply_type``; its refusal, which is none, as it came."""
        forwarded = await self._send(endpoint, request, body)
        if forwarded.response.status_code >= 400:
            return self._as_it_came(forwarded)
        return Codec.decode(reply_type, json.loads(forwarded.response.content or b"{}"))

    @staticmethod
    async def form(request: "Request") -> bytes:
        """A multipart request, whole.

        Raises:
            TooLarge: it is over :data:`~omnia_infer.gateway.api.policy.limits.MAX_BODY_BYTES`.
        """
        body = await CappedBody().read(request)
        if body is None:
            raise TooLarge(f"the request is over {MAX_BODY_BYTES // (1024 * 1024)} MB")
        return body

    async def _send(self, endpoint: "Endpoint", request: "Request", body: bytes,
                    streaming: bool = False) -> "Forwarded":
        """``body`` on to a model, with the request's own headers."""
        return await self._inference.call(endpoint.kind, UpstreamCall(
            endpoint.method, endpoint.path, body, dict(request.headers), streaming=streaming))

    @staticmethod
    def _as_it_came(forwarded: "Forwarded", untyped: str = "application/json") -> Response:
        response = forwarded.response
        content_type = response.headers.get("content-type", "") or untyped
        if "text/event-stream" in content_type:
            return StreamingResponse(StreamRelay.chunks(forwarded),
                                     status_code=response.status_code, media_type=content_type)
        return Response(content=response.content, status_code=response.status_code,
                        media_type=content_type)
