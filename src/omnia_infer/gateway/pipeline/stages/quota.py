"""``Quota``: whether the request's tenant may ask now (``[tenants]``, D24). It passes the gate
first, then waits in its tenant's fair turn; a request that finds no place is given back, and what
a reply used is charged once it is over."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from omnia_infer.core.contracts.admission.flow import Flow
from omnia_infer.core.contracts.admission.refusals import Displaced, NotNow
from omnia_infer.core.contracts.quota.source import ModelNotAllowed, OverQuota
from omnia_infer.core.errors import Forbidden
from omnia_infer.core.failures import RateLimited
from omnia_infer.gateway.pipeline.exchange import Exchange, Forwarded, Onward

if TYPE_CHECKING:
    from omnia_infer.gateway.quota.gate import QuotaGate
    from omnia_infer.gateway.quota.metrics import TenantMetrics


class Quota:
    def __init__(self, gate: "QuotaGate", metrics: Optional["TenantMetrics"] = None) -> None:
        self.gate = gate
        self._metrics = metrics

    async def __call__(self, exchange: Exchange, onward: Onward) -> Forwarded:
        """Raises:
            Forbidden: its tenant may not use the model.
            RateLimited: its tenant is over a limit (429 ``rate_limited``, ``Retry-After``).
        """
        tenant = exchange.context.tenant if exchange.context is not None else ""
        model = exchange.ref.id
        try:
            admission = await self.gate.admit(tenant, model)
        except ModelNotAllowed as exc:
            self._decided(tenant, "model")
            raise Forbidden(f"this token's tenant may not use {model!r}", model=model) from exc
        except OverQuota as exc:
            self._decided(tenant, "rate_limited")
            raise RateLimited(str(exc), tenant=tenant, limit=exc.limit.value,
                              retry_after=exc.retry_after) from exc
        self._decided(tenant, "admitted")
        exchange.flow = Flow(tenant, admission.terms.weight or 1.0, admission.terms.priority.rank)
        exchange.endings.append(admission.end)
        try:
            return await onward(exchange)
        except NotNow as refusal:
            admission.refund()
            if isinstance(refusal, Displaced):
                self._decided(tenant, "displaced")
            raise
        except BaseException:
            admission.end(None)
            raise

    def _decided(self, tenant: str, decision: str) -> None:
        if self._metrics is not None:
            self._metrics.decided(tenant, decision)
