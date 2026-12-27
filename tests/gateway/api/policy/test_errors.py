"""The one error model every route answers through (§2.8): a contract test per ``ErrorCode``,
not per route — there is exactly one handler (``ErrorHandlers.infer_failure``), so proving its
output once for every code it can be given covers every route that can raise it, by
construction. ``test_container.py``'s own route tests additionally prove a few of these reach a
real HTTP response unchanged (``unauthorized`` from ``AccessGuard``, ``forbidden`` from
``ApiDependencies.require``, ``model_not_prepared``/``unsupported_mode`` from a real service).
"""

from __future__ import annotations

import json

import pytest
from fastapi.exceptions import RequestValidationError

from omnia_infer.client.errors import STATUS_OF, ErrorCode
from omnia_infer.core import errors, failures
from omnia_infer.gateway.api.policy.errors import ErrorHandlers

#: Every ``InferFailure`` subclass, with the extra kwargs its own ``__init__`` requires.
_CASES: tuple[tuple[type, dict], ...] = (
    (errors.Forbidden, {}),
    (errors.BadRequest, {}),
    (errors.NotFound, {}),
    (errors.TooLarge, {}),
    (errors.NotConfigured, {}),
    (failures.UnknownModel, {"model": "m"}),
    (failures.ModelNotReady, {"model": "m", "mode": "cpu", "missing": "weights"}),
    (failures.ModelNotPrepared, {"model": "m", "mode": "cpu"}),
    (failures.ModelNotOffered, {"model": "m", "mode": "cpu", "filter": "text:*"}),
    (failures.ModeUnsupported, {"reason_code": "no_build"}),
    (failures.EngineUnusableFailure, {}),
    (errors.Busy, {}),
    (failures.DiskFull, {}),
    (failures.FetchFailed, {}),
    (failures.GpuUnavailable, {}),
    (failures.EngineBusyFailure, {}),
    (failures.QueueFullFailure, {}),
    (failures.RateLimited, {"tenant": "team-a", "limit": "requests_per_minute"}),
    (failures.EngineError, {}),
    (failures.ExceedContextSize, {}),
    (failures.ModelNotInstalled, {"model": "m", "mode": "gpu"}),
    (failures.LanguageUnsupported, {"languages": ["en"]}),
)
#: Every code the cases above must cover between them (the client's own stable contract).
_EVERY_CODE = {getattr(ErrorCode, name) for name in dir(ErrorCode) if not name.startswith("_")}
#: Raised directly as an ``ErrorResponse`` by ``AccessGuard`` (a request the token itself
#: refuses, before any service sees it) — never through an ``InferFailure``, so there is no
#: case for them here; ``test_container.py``'s own ``401`` test is their contract test. And
#: ``internal_error``, the telemetry middleware's answer to an exception no handler takes
#: (``test_telemetry.py`` is its contract test).
_RAISED_OUTSIDE_INFER_FAILURE = frozenset({ErrorCode.UNAUTHORIZED, ErrorCode.LOCKED,
                                           ErrorCode.INTERNAL_ERROR})


def test_every_error_code_has_a_case():
    covered = {cls.code for cls, _kwargs in _CASES} | _RAISED_OUTSIDE_INFER_FAILURE
    assert covered == _EVERY_CODE


@pytest.mark.parametrize("cls, kwargs", _CASES, ids=lambda v: getattr(v, "code", None) or "")
async def test_the_body_and_status_for_every_code(cls, kwargs):
    failure = cls("a human-readable reason", **kwargs)

    response = await ErrorHandlers.infer_failure(None, failure)

    assert response.status_code == STATUS_OF[cls.code]
    body = json.loads(response.body)
    error = body["error"]
    assert error["message"] == "a human-readable reason"
    assert error["type"] == cls.code and error["code"] == cls.code
    assert error["param"] is None
    for key, value in kwargs.items():
        if key != "filter":  # ModelNotOffered's own kwarg; "filter" shadows the builtin, fine
            assert error[key] == value


@pytest.mark.parametrize("cls, kwargs", [(failures.ModelNotReady, {"model": "m", "mode": "gpu",
                                                                   "missing": "weights"}),
                                         (failures.GpuUnavailable, {}),
                                         (failures.EngineBusyFailure, {}),
                                         (failures.QueueFullFailure, {}),
                                         (failures.RateLimited, {"tenant": "t", "limit": ""}),
                                         (failures.DisplacedFailure, {})])
async def test_a_retryable_failure_carries_retry_after(cls, kwargs):
    failure = cls("try later", **kwargs)

    response = await ErrorHandlers.infer_failure(None, failure)

    assert "Retry-After" in response.headers


async def test_what_cannot_be_read_is_named_and_the_routes_own_file_is_not():
    response = await ErrorHandlers.validation_error(None, RequestValidationError(
        [{"type": "missing", "loc": ("body", "model"), "msg": "Field required", "input": {}},
         {"type": "json_invalid", "loc": ("body", 1), "msg": "JSON decode error",
          "ctx": {"error": "Expecting value"}},
         {"type": "value_error", "loc": ("query", "n"), "msg": "Value error, too many",
          "ctx": {"error": ValueError("too many")}}],
        endpoint_ctx={"function": "chat", "path": "POST /v1/chat/completions", "line": 10,
                      "file": "/home/learner/omnia-infer/chat.py"}))

    assert response.status_code == 400
    error = json.loads(response.body)["error"]
    assert error["code"] == ErrorCode.BAD_REQUEST
    assert error["message"] == ("the request cannot be read: body.model: Field required; "
                                "body.1: JSON decode error (Expecting value); "
                                "query.n: Value error, too many")


async def test_a_displaced_request_is_429_queue_full_fair_share():
    response = await ErrorHandlers.infer_failure(None, failures.DisplacedFailure("gone"))
    error = json.loads(response.body)["error"]
    assert response.status_code == 429 and response.headers["Retry-After"] == "5"
    assert (error["code"], error["reason"]) == ("queue_full", "fair_share")


async def test_a_rate_limited_request_names_its_limit_and_when_to_come_back():
    failure = failures.RateLimited("over", tenant="team-a", limit="concurrent", retry_after=7)
    response = await ErrorHandlers.infer_failure(None, failure)
    error = json.loads(response.body)["error"]
    assert response.status_code == 429 and response.headers["Retry-After"] == "7"
    assert (error["code"], error["tenant"], error["limit"]) == ("rate_limited", "team-a",
                                                                "concurrent")
