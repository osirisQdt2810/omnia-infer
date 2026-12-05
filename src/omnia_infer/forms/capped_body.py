"""A request body read no further than a limit."""

from __future__ import annotations

from typing import Any, Optional

#: The largest body a speech request may carry: ten minutes of 48 kHz 16-bit stereo WAV, with
#: headroom. A larger one is refused before it is read into memory.
MAX_BODY_BYTES = 120 * 1024 * 1024


class CappedBody:
    """Reads a Starlette request's body, refusing one over ``limit`` bytes (by default
    :data:`MAX_BODY_BYTES`, looked up as it is read)."""

    def __init__(self, limit: Optional[int] = None) -> None:
        self.limit = limit

    async def read(self, request: Any) -> Optional[bytes]:
        """The body, or None when it is over the limit: refused by its declared length before
        anything is read, and otherwise read no further than the limit."""
        limit = MAX_BODY_BYTES if self.limit is None else self.limit
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            return None
        chunks, size = [], 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                return None
            chunks.append(chunk)
        return b"".join(chunks)
