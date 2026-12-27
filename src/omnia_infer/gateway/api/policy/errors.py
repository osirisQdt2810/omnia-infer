"""``ErrorHandlers``: the ONE place that turns an ``InferFailure`` (or a body FastAPI itself
refused) into the one error body every route answers with (§2.8).

Holds: ``ErrorResponse``, ``ErrorHandlers``.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from omnia_infer.client.errors import STATUS_OF, ErrorBody, ErrorCode, ErrorDetail
from omnia_infer.core.errors import InferFailure, retry_after_of


class ErrorResponse(JSONResponse):
    def __init__(self, status: int, message: str, code: str,
                headers: Optional[dict] = None, **extra) -> None:
        body = ErrorBody(ErrorDetail(message, code, **extra))
        super().__init__(body.to_dict(), status_code=status, headers=headers)


class ErrorHandlers:
    @staticmethod
    def register(app) -> None:
        app.add_exception_handler(InferFailure, ErrorHandlers.infer_failure)
        app.add_exception_handler(RequestValidationError, ErrorHandlers.validation_error)

    @staticmethod
    async def infer_failure(_request, exc: InferFailure) -> ErrorResponse:
        headers = {}
        retry_after = retry_after_of(exc)
        if retry_after is not None:
            headers["Retry-After"] = str(retry_after)
        return ErrorResponse(exc.status, exc.message, exc.code, headers or None, **exc.extra)

    @staticmethod
    async def validation_error(_request, exc: RequestValidationError) -> ErrorResponse:
        """Each thing that could not be read, by its place in the request. Never ``str(exc)``: it
        names the route's own file on this server."""
        wrong = "; ".join(map(ErrorHandlers._wrong, exc.errors()))
        return ErrorResponse(STATUS_OF[ErrorCode.BAD_REQUEST],
                             f"the request cannot be read: {wrong}", ErrorCode.BAD_REQUEST)

    @staticmethod
    def _wrong(error: Mapping[str, Any]) -> str:
        why = (error.get("ctx") or {}).get("error")  # what is no JSON, and where it stops being it
        return (f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
                f"{f' ({why})' if isinstance(why, str) else ''}")
