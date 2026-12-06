"""``InferFailure`` and its subclasses: a service raises one of these, and
:class:`~omnia_infer.api.error_handlers.ErrorHandlers` alone turns it into an HTTP response
(§2.8's error model). No FastAPI, no httpx: a service module may be imported and tested without
either.
"""

from __future__ import annotations

from typing import Any, Optional

from omnia_infer_client.errors import STATUS_OF, ErrorCode


class InferFailure(Exception):
    """One route's refusal: a stable ``code`` (:class:`~omnia_infer_client.errors.ErrorCode`),
    its HTTP status, and whatever extra fields the body carries alongside ``message``."""

    code: str = ErrorCode.ENGINE_ERROR

    def __init__(self, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.message = message
        self.extra = extra

    @property
    def status(self) -> int:
        return STATUS_OF[self.code]


class Forbidden(InferFailure):
    """A defense-in-depth check (``ApiDependencies.require``): the middleware already enforces
    this per :class:`~omnia_infer.api.security.scope_policy.ScopePolicy`."""

    code = ErrorCode.FORBIDDEN


class BadRequest(InferFailure):
    code = ErrorCode.BAD_REQUEST


class NotFound(InferFailure):
    code = ErrorCode.NOT_FOUND


class TooLarge(InferFailure):
    code = ErrorCode.TOO_LARGE


class NotConfigured(InferFailure):
    code = ErrorCode.NOT_CONFIGURED


class UnknownModel(InferFailure):
    """A choice names a model id nothing pinned has ever heard of (``PUT /admin/selection``,
    ``PUT /setup``) — a usage mistake, never a server fault."""

    code = ErrorCode.UNKNOWN_MODEL

    def __init__(self, message: str, *, model: str, **extra: Any) -> None:
        super().__init__(message, model=model, **extra)


class ModelNotReady(InferFailure):
    code = ErrorCode.MODEL_NOT_READY

    def __init__(self, message: str, *, model: str, mode: str, missing: str,
                retry_after: int = 5, **extra: Any) -> None:
        super().__init__(message, model=model, mode=mode, missing=missing, **extra)
        self.retry_after = retry_after


class ModelNotPrepared(InferFailure):
    code = ErrorCode.MODEL_NOT_PREPARED

    def __init__(self, message: str, *, model: str, mode: str, **extra: Any) -> None:
        super().__init__(message, model=model, mode=mode, **extra)


class ModelNotOffered(InferFailure):
    code = ErrorCode.MODEL_NOT_OFFERED

    def __init__(self, message: str, *, model: str, mode: str, filter: str,  # noqa: A002
                **extra: Any) -> None:
        super().__init__(message, model=model, mode=mode, filter=filter, **extra)


class ModeUnsupported(InferFailure):
    code = ErrorCode.MODE_UNSUPPORTED

    def __init__(self, message: str, *, reason_code: str, **extra: Any) -> None:
        super().__init__(message, reason_code=reason_code, **extra)


class EngineUnusableFailure(InferFailure):
    code = ErrorCode.ENGINE_UNUSABLE


class Busy(InferFailure):
    code = ErrorCode.BUSY


class DiskFull(InferFailure):
    code = ErrorCode.DISK_FULL


class FetchFailed(InferFailure):
    code = ErrorCode.FETCH_FAILED


class GpuUnavailable(InferFailure):
    code = ErrorCode.GPU_UNAVAILABLE

    def __init__(self, message: str, *, retry_after: int = 120, **extra: Any) -> None:
        super().__init__(message, **extra)
        self.retry_after = retry_after


class QueueFullFailure(InferFailure):
    code = ErrorCode.QUEUE_FULL

    def __init__(self, message: str, *, retry_after: int = 5, **extra: Any) -> None:
        super().__init__(message, **extra)
        self.retry_after = retry_after


class EngineError(InferFailure):
    code = ErrorCode.ENGINE_ERROR


class ExceedContextSize(InferFailure):
    code = ErrorCode.EXCEED_CONTEXT_SIZE_ERROR


class ModelNotServedFailure(InferFailure):
    code = ErrorCode.MODEL_NOT_SERVED


def retry_after_of(failure: InferFailure) -> Optional[int]:
    return getattr(failure, "retry_after", None)
