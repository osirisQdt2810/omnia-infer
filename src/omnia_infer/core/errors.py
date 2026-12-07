"""The errors every layer may raise: a configuration's, and the error-model base.

    ConfigError     the configuration cannot be run as written
    InferFailure    one route's refusal: a stable ``code``, its HTTP status, extra body fields;
                    the generic refusals BadRequest, NotFound, Forbidden, TooLarge, NotConfigured
                    and Busy; ``retry_after_of()``

A service raises an ``InferFailure`` and the API's ``ErrorHandlers`` alone turns it into an HTTP
response (§2.8's error model). No FastAPI, no httpx here.
"""

from __future__ import annotations

from typing import Any, Optional

from omnia_infer.client.errors import STATUS_OF, ErrorCode


class ConfigError(ValueError):
    """The configuration cannot be run as written."""


class InferFailure(Exception):
    """One route's refusal: a stable ``code`` (:class:`~omnia_infer.client.errors.ErrorCode`),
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
    """The token lacks the scope a route needs (a defense-in-depth check: the access middleware
    already enforces it)."""

    code = ErrorCode.FORBIDDEN


class BadRequest(InferFailure):
    code = ErrorCode.BAD_REQUEST


class NotFound(InferFailure):
    code = ErrorCode.NOT_FOUND


class TooLarge(InferFailure):
    code = ErrorCode.TOO_LARGE


class NotConfigured(InferFailure):
    code = ErrorCode.NOT_CONFIGURED


class Busy(InferFailure):
    code = ErrorCode.BUSY


def retry_after_of(failure: InferFailure) -> Optional[int]:
    return getattr(failure, "retry_after", None)
