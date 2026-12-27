"""``TenantMetrics``: what each tenant asked for and used (D22), only under tenancy
(``[tenants]``): a server without it renders none of these.

    omnia_infer_tenant_requests_total{tenant,decision}       admitted | rate_limited | model |
                                                             displaced
    omnia_infer_tenant_tokens_total{tenant,kind,source}      prompt | completion; reported |
                                                             estimated
    omnia_infer_tenant_request_seconds{tenant}               arrival to the response's headers
    omnia_infer_tenant_first_chunk_seconds{tenant}           a streamed reply: to its first byte
    omnia_infer_tenant_requests_in_flight{tenant}            admitted and not yet ended

``tenant`` is bounded by what the operator made (the token store and ``[tenants]``); it is
visible to any token with ``models.read``, as all of ``/metrics`` is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from omnia_infer.core.telemetry import MetricRegistry
    from omnia_infer.inference.serving.quota.gate import QuotaGate
    from omnia_infer.inference.serving.quota.usage import Usage


class TenantMetrics:
    """The tenants' instruments, made once on ``registry``; told every reply's usage by
    ``gate``."""

    def __init__(self, registry: "MetricRegistry", gate: "QuotaGate") -> None:
        self._requests = registry.counter(
            "omnia_infer_tenant_requests_total", "Requests by tenant, by what the gateway "
            "decided: admitted, rate_limited (over a limit), model (a model it may not use) or "
            "displaced (its place went to a tenant under its share).", ("tenant", "decision"))
        self._tokens = registry.counter(
            "omnia_infer_tenant_tokens_total", "Tokens by tenant: prompt or completion, as the "
            "engine reported them or as estimated from the reply's size.",
            ("tenant", "kind", "source"))
        self._seconds = registry.histogram(
            "omnia_infer_tenant_request_seconds", "Seconds from a tenant's request's arrival "
            "to its response's headers.", ("tenant",))
        self._first_chunk = registry.histogram(
            "omnia_infer_tenant_first_chunk_seconds", "Seconds from a tenant's streamed "
            "request's arrival to the first byte of its reply.", ("tenant",))
        registry.gauge("omnia_infer_tenant_requests_in_flight", "A tenant's requests admitted "
                       "and not yet ended.", ("tenant",),
                       lambda: [({"tenant": tenant}, float(count))
                                for tenant, count in gate.in_flight().items()])
        gate.on_usage = self.used

    def decided(self, tenant: str, decision: str) -> None:
        self._requests.inc(tenant=tenant, decision=decision)

    def used(self, tenant: str, usage: "Usage") -> None:
        source = "estimated" if usage.estimated else "reported"
        for kind, count in (("prompt", usage.prompt_tokens),
                            ("completion", usage.completion_tokens)):
            if count:
                self._tokens.inc(count, tenant=tenant, kind=kind, source=source)

    def finished(self, tenant: str, seconds: float, first_chunk: Optional[float]) -> None:
        self._seconds.observe(seconds, tenant=tenant)
        if first_chunk is not None:
            self._first_chunk.observe(first_chunk, tenant=tenant)
