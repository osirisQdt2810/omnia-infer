"""The one error body every route of the gateway answers with."""

from __future__ import annotations

from typing import Optional

from fastapi.responses import JSONResponse


class ErrorResponse(JSONResponse):
    """``{"error": {"message": ..., "type": <code>}}`` with its status, as OpenAI's API shapes
    an error: a client reads the same body whichever route refused it."""

    def __init__(self, status: int, message: str, kind: str,
                 headers: Optional[dict] = None) -> None:
        super().__init__({"error": {"message": message, "type": kind}}, status_code=status,
                         headers=headers)
