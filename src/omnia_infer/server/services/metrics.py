"""``GatewayMetrics``: what the gateway records per request, and the refusals it answers.

    omnia_infer_build_info{version}                           1
    omnia_infer_requests_total{route,method,status,model,mode}
    omnia_infer_request_seconds{route,model,mode}             start to the response's headers
    omnia_infer_first_chunk_seconds{model,mode}               a streamed reply: to its first byte
    omnia_infer_stream_seconds{model,mode,outcome}            completed | disconnected
    omnia_infer_refusals_total{model,mode,code}               queue_full | model_not_ready |
                                                              gpu_unavailable | engine_busy

A label value is only ever a route template, a known HTTP method (``other`` for any else), a
resolved model id and mode, an HTTP status or one of the fixed words above: never a token's name,
a client's address, a prompt or a raw path. Under tenancy (``[tenants]``) the tenants' own
instruments (``TenantMetrics``) are labelled with the tenant, a name the operator made (by
default a token's name), bounded by the token store and ``[tenants]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.core.telemetry import MetricRegistry


class GatewayMetrics:
    """The gateway's own instruments, made once on ``registry``."""

    def __init__(self, registry: "MetricRegistry", version: str) -> None:
        self.registry = registry
        registry.gauge("omnia_infer_build_info", "The gateway's version.", ("version",),
                       lambda: [({"version": version}, 1.0)])
        self._requests = registry.counter(
            "omnia_infer_requests_total", "Requests answered.",
            ("route", "method", "status", "model", "mode"))
        self._request_seconds = registry.histogram(
            "omnia_infer_request_seconds", "Seconds from a request's arrival to its response's "
            "headers.", ("route", "model", "mode"))
        self._first_chunk = registry.histogram(
            "omnia_infer_first_chunk_seconds", "Seconds from a streamed request's arrival to the "
            "first byte of its reply.", ("model", "mode"))
        self._stream_seconds = registry.histogram(
            "omnia_infer_stream_seconds", "Seconds from a streamed request's arrival to the end "
            "of its reply, or to the client going away.", ("model", "mode", "outcome"))
        self._refusals = registry.counter(
            "omnia_infer_refusals_total", "Requests answered 'not now', by code.",
            ("model", "mode", "code"))

    def finished(self, *, route: str, method: str, status: int, model: str, mode: str,
                 seconds: float, first_chunk: Optional[float], stream_seconds: Optional[float],
                 outcome: str) -> None:
        """One request answered: ``seconds`` to its headers; for a streamed reply, its first
        chunk and its whole stream, ``completed`` or ``disconnected``."""
        self._requests.inc(route=route, method=method, status=str(status), model=model,
                           mode=mode)
        self._request_seconds.observe(seconds, route=route, model=model, mode=mode)
        if first_chunk is not None:
            self._first_chunk.observe(first_chunk, model=model, mode=mode)
        if stream_seconds is not None:
            self._stream_seconds.observe(stream_seconds, model=model, mode=mode, outcome=outcome)

    def refused(self, ref: "ModelRef", code: str) -> None:
        """A request for ``ref`` answered ``code`` (a 503 the client may retry)."""
        self._refusals.inc(model=ref.id, mode=ref.mode.value, code=code)
