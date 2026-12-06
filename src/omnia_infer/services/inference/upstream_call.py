"""``UpstreamCall``: one request to a served model, as a plain value."""

from __future__ import annotations

import dataclasses
from typing import Mapping


@dataclasses.dataclass(frozen=True)
class UpstreamCall:
    method: str
    path: str
    body: bytes
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: Whether the reply may be ``text/event-stream`` and should be relayed chunk by chunk.
    streaming: bool = False
