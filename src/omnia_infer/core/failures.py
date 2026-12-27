"""The model and engine refusals a service raises, on :class:`~omnia_infer.core.errors.
InferFailure`; :class:`~omnia_infer.gateway.api.policy.errors.ErrorHandlers` alone turns one into
an HTTP response (§2.8's error model). No FastAPI, no httpx: a service module may be imported
and tested without either.

Holds: ``UnknownModel``, ``ModelNotReady``, ``ModelNotPrepared``, ``ModelNotOffered``,
``ModelNotInstalled``, ``ModeUnsupported``, ``EngineUnusableFailure``, ``DiskFull``,
``FetchFailed``, ``GpuUnavailable``, ``EngineBusyFailure``, ``QueueFullFailure``,
``SaturatedFailure``, ``DisplacedFailure``, ``RateLimited``, ``EngineError``,
``ExceedContextSize``, ``LanguageUnsupported``.
"""

from __future__ import annotations

from typing import Any

from omnia_infer.client.errors import ErrorCode
from omnia_infer.core.errors import InferFailure


class UnknownModel(InferFailure):
    """A request names a model id nothing pinned has ever heard of — a usage mistake, never a
    server fault."""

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


class ModelNotInstalled(InferFailure):
    """A known model whose weights are not installed in the mode asked for (``mode``), or in any
    mode this server can run it in (``mode`` "")."""

    code = ErrorCode.MODEL_NOT_INSTALLED

    def __init__(self, message: str, *, model: str, mode: str, **extra: Any) -> None:
        super().__init__(message, model=model, mode=mode, **extra)


class LanguageUnsupported(InferFailure):
    """A live transcription asked for a language its model cannot stream (1.5): ``languages``
    names those it can."""

    code = ErrorCode.LANGUAGE_UNSUPPORTED

    def __init__(self, message: str, *, languages: "list[str]", **extra: Any) -> None:
        super().__init__(message, languages=languages, **extra)


class ModeUnsupported(InferFailure):
    code = ErrorCode.MODE_UNSUPPORTED

    def __init__(self, message: str, *, reason_code: str, **extra: Any) -> None:
        super().__init__(message, reason_code=reason_code, **extra)


class EngineUnusableFailure(InferFailure):
    code = ErrorCode.ENGINE_UNUSABLE


class DiskFull(InferFailure):
    code = ErrorCode.DISK_FULL


class FetchFailed(InferFailure):
    code = ErrorCode.FETCH_FAILED


class GpuUnavailable(InferFailure):
    code = ErrorCode.GPU_UNAVAILABLE

    def __init__(self, message: str, *, retry_after: int = 120, **extra: Any) -> None:
        super().__init__(message, **extra)
        self.retry_after = retry_after


class EngineBusyFailure(InferFailure):
    """The model's device is taken right now: another model holds it, or is still finishing its
    requests before handing it over (the serving layer's ``EngineBusy``)."""

    code = ErrorCode.ENGINE_BUSY

    def __init__(self, message: str, *, retry_after: int = 15, **extra: Any) -> None:
        super().__init__(message, **extra)
        self.retry_after = retry_after


class QueueFullFailure(InferFailure):
    code = ErrorCode.QUEUE_FULL

    def __init__(self, message: str, *, retry_after: int = 5, **extra: Any) -> None:
        super().__init__(message, **extra)
        self.retry_after = retry_after


class SaturatedFailure(QueueFullFailure):
    """Every replica of the model is over its saturation threshold (``[routing] saturation =
    "enforce"``): 429, with the code ``queue_full`` every client already knows, ``reason``
    ``saturated``, and ``Retry-After``."""

    def __init__(self, message: str, *, retry_after: int = 5, **extra: Any) -> None:
        super().__init__(message, retry_after=retry_after, reason="saturated", **extra)

    @property
    def status(self) -> int:
        return 429


class DisplacedFailure(QueueFullFailure):
    """Its place in a full waiting room went to a tenant under its fair share, or of a higher
    priority (D23): 429, ``queue_full``, ``reason`` ``fair_share``, and ``Retry-After``."""

    def __init__(self, message: str, *, retry_after: int = 5, **extra: Any) -> None:
        super().__init__(message, retry_after=retry_after, reason="fair_share", **extra)

    @property
    def status(self) -> int:
        return 429


class RateLimited(InferFailure):
    """The token's tenant is over one of its limits (``[tenants]``, D24): 429
    ``rate_limited``, the ``tenant`` and the ``limit`` that bound, and ``Retry-After``."""

    code = ErrorCode.RATE_LIMITED

    def __init__(self, message: str, *, tenant: str, limit: str, retry_after: int = 1,
                 **extra: Any) -> None:
        super().__init__(message, tenant=tenant, limit=limit, **extra)
        self.retry_after = retry_after


class EngineError(InferFailure):
    code = ErrorCode.ENGINE_ERROR


class ExceedContextSize(InferFailure):
    code = ErrorCode.EXCEED_CONTEXT_SIZE_ERROR

