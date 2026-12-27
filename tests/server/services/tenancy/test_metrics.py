"""``TenantMetrics``: each tenant's decisions, tokens (reported or estimated), latency and
requests in flight, on the one registry."""

from __future__ import annotations

from omnia_infer.core.home.tenants import TenancySettings, TenantPolicy
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.inference.serving.ledger import QuotaLedger
from omnia_infer.inference.serving.quota.gate import QuotaGate
from omnia_infer.inference.serving.quota.usage import Usage
from omnia_infer.server.services.tenancy.metrics import TenantMetrics


async def test_every_family_is_recorded():
    registry = MetricRegistry()
    gate = QuotaGate(QuotaLedger(TenancySettings(TenantPolicy())))
    metrics = TenantMetrics(registry, gate)
    metrics.decided("a", "admitted")
    metrics.decided("a", "rate_limited")
    admission = await gate.admit("a", "m")
    text = registry.render()
    assert 'omnia_infer_tenant_requests_in_flight{tenant="a"} 1' in text
    admission.end(Usage(12, 3))
    (await gate.admit("a", "m")).end(Usage(40, 0, estimated=True))
    metrics.finished("a", 0.25, 0.05)
    metrics.finished("a", 0.5, None)
    text = registry.render()
    assert 'omnia_infer_tenant_requests_total{tenant="a",decision="admitted"} 1' in text
    assert 'omnia_infer_tenant_requests_total{tenant="a",decision="rate_limited"} 1' in text
    assert ('omnia_infer_tenant_tokens_total{tenant="a",kind="prompt",source="reported"} 12'
            in text)
    assert ('omnia_infer_tenant_tokens_total{tenant="a",kind="completion",source="reported"} 3'
            in text)
    assert ('omnia_infer_tenant_tokens_total{tenant="a",kind="prompt",source="estimated"} 40'
            in text)
    assert 'kind="completion",source="estimated"' not in text
    assert 'omnia_infer_tenant_request_seconds_count{tenant="a"} 2' in text
    assert 'omnia_infer_tenant_first_chunk_seconds_count{tenant="a"} 1' in text
    assert 'omnia_infer_tenant_requests_in_flight{tenant="a"} 0' in text
