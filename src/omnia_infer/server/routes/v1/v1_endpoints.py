"""Which kind of model each first ``/v1`` segment is for, and what is served under it."""

from __future__ import annotations

import dataclasses
from typing import Optional

from omnia_infer.server.error_response import ErrorResponse


@dataclasses.dataclass(frozen=True)
class V1Endpoint:
    """A first ``/v1`` segment whose requests go to one kind of model, and the one path under it
    that is served: sent on, the text model would answer the others with a 404 of its own,
    after a cold start."""

    kind: str
    served: tuple[str, ...]
    #: Where the client should go instead, in the 404's words.
    hint: str

    def refusal(self, segments: list[str]) -> Optional[ErrorResponse]:
        """A 404 for any path under this segment but the served one; None for that one."""
        if list(self.served) == segments:
            return None
        return ErrorResponse(404, f"/v1/{'/'.join(segments)} is not served here; {self.hint}",
                             "not_found")


class V1Endpoints:
    """The endpoints by first segment; any other segment is the text model's."""

    #: The kind of model a segment no endpoint claims is for.
    DEFAULT_KIND = "text"

    def __init__(self, endpoints: dict[str, V1Endpoint]) -> None:
        self._endpoints = dict(endpoints)

    @classmethod
    def default(cls) -> V1Endpoints:
        return cls({
            "images": V1Endpoint("image", ("images", "generations"),
                                 "images come from /v1/images/generations"),
            "audio": V1Endpoint("stt", ("audio", "transcriptions"),
                                "speech is recognised at /v1/audio/transcriptions"),
        })

    def kind_of(self, segments: list[str]) -> str:
        endpoint = self._endpoints.get(segments[0])
        return endpoint.kind if endpoint is not None else self.DEFAULT_KIND

    def refusal(self, segments: list[str]) -> Optional[ErrorResponse]:
        """A 404 for a path its endpoint does not serve; None when it is served."""
        endpoint = self._endpoints.get(segments[0])
        return endpoint.refusal(segments) if endpoint is not None else None
