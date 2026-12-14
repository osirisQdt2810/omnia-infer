"""``GatewayMetrics``: what the gateway records per request, and the refusals it answers; and
``GatewayProcessMetrics``: a multi-process gateway's own (0.18), made only where workers run.

    omnia_infer_build_info{version}                           1
    omnia_infer_kv_implementation_info{implementation}        1: rust | python, the KV keys
                                                              and index this process runs (D43)
    omnia_infer_requests_total{route,method,status,model,mode}
    omnia_infer_request_seconds{route,model,mode}             start to the response's headers
    omnia_infer_first_chunk_seconds{model,mode}               a streamed reply: to its first byte
    omnia_infer_stream_seconds{model,mode,outcome}            completed | disconnected
    omnia_infer_refusals_total{model,mode,code}               queue_full | model_not_ready |
                                                              gpu_unavailable | engine_busy
    omnia_infer_calibrations_total{engine,mode,outcome}       measured | skipped | failed |
                                                              timeout (1.1: after a prepare or
                                                              a fetch, or models calibrate)

With ``[gateway] workers`` above 1 (every one summed over the processes by the supervisor's
``/metrics``):

    omnia_infer_gateway_workers{state}                        ready | starting | draining
    omnia_infer_gateway_worker_restarts_total{reason}         exited | fenced
    omnia_infer_gateway_worker_requests_total{process}        gw-0, gw-1, ...: requests each took
    omnia_infer_gateway_admit_seconds                         an admit's round trip to the
                                                              supervisor, less its wait there
    omnia_infer_gateway_cpu_seconds{process}                  supervisor | gw-0 ...: CPU used
    omnia_infer_gateway_scrape_misses_total                   a worker that missed a scrape
    omnia_infer_gateway_worker_info{implementation,version}   python | go (1.1): the workers
                                                              of each implementation
    omnia_infer_gateway_unread_prompts_total                  a request a worker sent with no
                                                              routing digest (native only, 1.1)

A label value is only ever a route template, a known HTTP method (``other`` for any else), a
resolved model id and mode, an HTTP status or one of the fixed words above: never a token's name,
a client's address, a prompt or a raw path. Under tenancy (``[tenants]``) the tenants' own
instruments (``TenantMetrics``) are labelled with the tenant, a name the operator made (by
default a token's name), bounded by the token store and ``[tenants]``.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable, Mapping, Optional

from omnia_infer.core.kv_keys import KvKeysSelector

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.core.telemetry import MetricRegistry


class GatewayMetrics:
    """The gateway's own instruments, made once on ``registry``."""

    def __init__(self, registry: "MetricRegistry", version: str, *,
                 build_info: bool = True) -> None:
        """``build_info``: this registry says the version (False: a gateway worker's, summed
        into its supervisor's, which says it once)."""
        self.registry = registry
        if build_info:
            registry.gauge("omnia_infer_build_info", "The gateway's version.", ("version",),
                           lambda: [({"version": version}, 1.0)])
            registry.gauge("omnia_infer_kv_implementation_info", "The KV block keys and index "
                           "this process runs: rust or python.", ("implementation",),
                           lambda: [({"implementation": KvKeysSelector.implementation()}, 1.0)])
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
        self._calibrations = registry.counter(
            "omnia_infer_calibrations_total", "Speed calibrations run, by outcome.",
            ("engine", "mode", "outcome"))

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

    def calibrated(self, engine: str, mode: str, outcome: str) -> None:
        """One calibration ended: ``measured``, ``skipped``, ``failed`` or ``timeout``."""
        self._calibrations.inc(engine=engine, mode=mode, outcome=outcome)

    def refused(self, ref: "ModelRef", code: str) -> None:
        """A request for ``ref`` answered ``code`` (a 503 the client may retry)."""
        self._refusals.inc(model=ref.id, mode=ref.mode.value, code=code)


#: An admit's round trip: sub-millisecond to a second.
_ADMIT_BUCKETS = (0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.1, 1.0)


class GatewayProcessMetrics:
    """One process of a multi-process gateway: its CPU, and the supervisor's view of its workers
    (``supervisor``) or a worker's own requests and admits."""

    def __init__(self, registry: "MetricRegistry", process: str, *, supervisor: bool,
                 version: str = "") -> None:
        """``process``: ``supervisor``, or the worker's id; ``version``: a worker's
        omnia-infer version."""
        self.process = process
        registry.gauge("omnia_infer_gateway_cpu_seconds", "CPU seconds each gateway process "
                       "has used.", ("process",),
                       lambda: [({"process": process}, time.process_time())])
        #: The workers by state, read at each scrape (the supervisor's fleet sets it).
        self.states: Callable[[], Mapping[str, int]] = dict
        if supervisor:
            registry.gauge("omnia_infer_gateway_workers", "Gateway worker processes, by state.",
                           ("state",), lambda: [({"state": state}, float(count))
                                                for state, count in self.states().items()])
            self._restarts = registry.counter(
                "omnia_infer_gateway_worker_restarts_total", "Gateway workers started again, "
                "by why they ended: exited, or fenced (silent too long).", ("reason",))
            self._misses = registry.counter(
                "omnia_infer_gateway_scrape_misses_total", "Scrapes a gateway worker's metrics "
                "missed (it did not answer within a second).")
        else:
            self._requests = registry.counter(
                "omnia_infer_gateway_worker_requests_total", "Requests each gateway worker "
                "took from the shared socket.", ("process",))
            self._admits = registry.histogram(
                "omnia_infer_gateway_admit_seconds", "Seconds an admit took the gateway worker "
                "and the supervisor, its wait for a slot or a start aside.",
                buckets=_ADMIT_BUCKETS)
            # 1.1 (D44): the same families as the native worker's (metrics parity), summed by
            # the supervisor into how many workers of each implementation run.
            registry.gauge("omnia_infer_gateway_worker_info", "Gateway worker processes by "
                           "implementation (python or go) and version.",
                           ("implementation", "version"),
                           lambda: [({"implementation": "python", "version": version}, 1.0)])
            registry.counter(
                "omnia_infer_gateway_unread_prompts_total", "Requests a gateway worker sent "
                "with no routing digest: it could not read their prompt exactly as the router "
                "does (the native worker only; the router then reads nothing of them).")

    def restarted(self, reason: str) -> None:
        self._restarts.inc(reason=reason)

    def missed(self, count: int) -> None:
        self._misses.inc(float(count))

    def took(self) -> None:
        """This worker took a request."""
        self._requests.inc(process=self.process)

    def admitted(self, seconds: float) -> None:
        """An admit's round trip took ``seconds``, its wait at the supervisor aside."""
        self._admits.observe(max(0.0, seconds))
