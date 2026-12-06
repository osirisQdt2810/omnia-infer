"""0.5's own error ``type`` strings, for the codes the 0.6 error model spells differently.

0.6's :class:`~omnia_infer.services.failures.InferFailure` subclasses already share several of
0.5's exact codes (``forbidden``, ``bad_request``, ``busy``, ``disk_full``, ``fetch_failed``,
``engine_unusable``) — nothing to translate there. The rest get 0.5's own word, so a 0.5 Omnia's
``setup_job.setup_error_text``/``capabilities.reason_text`` (both tolerant of an unknown code,
but only these know the Vietnamese sentence) show the right one.
"""

from __future__ import annotations

from omnia_infer_client.errors import ErrorCode

#: 0.6 code -> 0.5's own word, where they differ.
_V05_CODE = {
    ErrorCode.NOT_FOUND: "unknown_model",
    ErrorCode.NOT_CONFIGURED: "engine_missing",
    ErrorCode.MODEL_NOT_READY: "unavailable",
    ErrorCode.MODEL_NOT_PREPARED: "unsupported_mode",
    ErrorCode.MODEL_NOT_OFFERED: "unsupported_mode",
    ErrorCode.MODE_UNSUPPORTED: "unsupported_mode",
    ErrorCode.GPU_UNAVAILABLE: "unavailable",
    ErrorCode.QUEUE_FULL: "busy",
    ErrorCode.ENGINE_ERROR: "failed",
    ErrorCode.EXCEED_CONTEXT_SIZE_ERROR: "bad_request",
    ErrorCode.MODEL_NOT_SERVED: "unknown_model",
}


def to_v05_code(code: str) -> str:
    """``code`` as 0.5 would have spelled it; unchanged where the two already agree."""
    return _V05_CODE.get(code, code)


class V05Refused(Exception):
    """A refusal with no 0.6 ``InferFailure`` equivalent (``no_job``, ``too_late``): 0.5's own
    code and status, not translated — there is nothing to translate FROM."""

    def __init__(self, message: str, code: str, status: int) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status
