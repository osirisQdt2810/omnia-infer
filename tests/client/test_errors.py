from __future__ import annotations

from omnia_infer.client.errors import ErrorBody, ErrorCode, ErrorDetail, InferError


def test_error_body_round_trips_with_extra_fields_at_the_top_level():
    body = ErrorBody(ErrorDetail("not ready", ErrorCode.MODEL_NOT_READY, model="qwen3-4b",
                                 mode="gpu", missing="weights"))
    wire = body.to_dict()
    assert wire == {"error": {"message": "not ready", "type": "model_not_ready",
                              "code": "model_not_ready", "param": None, "model": "qwen3-4b",
                              "mode": "gpu", "missing": "weights"}}
    again = ErrorBody.from_dict(wire)
    assert again.error.code == ErrorCode.MODEL_NOT_READY
    assert again.error.extra == {"model": "qwen3-4b", "mode": "gpu", "missing": "weights"}


def test_infer_error_carries_status_code_and_extra():
    error = InferError(409, ErrorCode.MODEL_NOT_PREPARED, "not prepared", model="x", mode="gpu")
    assert error.status == 409 and str(error) == "not prepared"
    assert error.extra == {"model": "x", "mode": "gpu"}


def test_every_error_code_has_a_status():
    from omnia_infer.client.errors import STATUS_OF

    for name in vars(ErrorCode):
        if name.isupper():
            code = getattr(ErrorCode, name)
            assert code in STATUS_OF, f"{code} has no HTTP status"


def test_engine_busy_is_a_retryable_503():
    from omnia_infer.client.errors import RETRY_AFTER_CODES, STATUS_OF

    assert STATUS_OF[ErrorCode.ENGINE_BUSY] == 503
    assert ErrorCode.ENGINE_BUSY in RETRY_AFTER_CODES
