"""A fake :class:`~omnia_infer_client.transport.Transport` that answers scripted responses."""

from __future__ import annotations

import json
from typing import Any, Iterator, Mapping, Optional

from omnia_infer_client.transport import TransportResponse


class FakeTransport:
    """Answers one scripted ``(status, body)`` per call, in order; records every request made."""

    def __init__(self, responses: list[tuple[int, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def request(self, method: str, url: str, *, headers: Mapping[str, str] = (),
               body: Optional[bytes] = None, timeout: float = 60.0) -> TransportResponse:
        self.calls.append({"method": method, "url": url, "headers": dict(headers), "body": body})
        status, data = self._responses.pop(0)
        payload = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
        return TransportResponse(status, {"content-type": "application/json"}, payload)

    def stream(self, method: str, url: str, *, headers: Mapping[str, str] = (),
              body: Optional[bytes] = None, timeout: float = 60.0) -> Iterator[bytes]:
        self.calls.append({"method": method, "url": url, "headers": dict(headers), "body": body})
        _status, data = self._responses.pop(0)
        chunks = data if isinstance(data, list) else [data]
        for chunk in chunks:
            yield chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8")
