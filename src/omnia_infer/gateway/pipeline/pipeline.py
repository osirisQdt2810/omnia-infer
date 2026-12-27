"""``Pipeline``: the way of every request to a model, step by step. The same steps in one process
and in a gateway worker; only whom two of them ask differs: which model is meant (``Models``), and
where there is a place for it (``Admission``)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional

from omnia_infer.core.contracts.admission.refusals import NotNow
from omnia_infer.core.telemetry import RequestContext
from omnia_infer.gateway.pipeline.exchange import Exchange, Forwarded
from omnia_infer.gateway.pipeline.stages.account import Account
from omnia_infer.gateway.pipeline.stages.dispatch import Dispatch
from omnia_infer.gateway.pipeline.stages.quota import Quota
from omnia_infer.gateway.pipeline.stages.resolve import Resolve

if TYPE_CHECKING:
    from omnia_infer.core.contracts.admission.grant import Admission
    from omnia_infer.gateway.metrics import GatewayMetrics
    from omnia_infer.gateway.pipeline.exchange import Onward, Stage, UpstreamCall
    from omnia_infer.gateway.pipeline.stages.account import Meters
    from omnia_infer.gateway.pipeline.stages.resolve import Models
    from omnia_infer.gateway.quota.gate import QuotaGate
    from omnia_infer.gateway.quota.metrics import TenantMetrics


class Pipeline:
    def __init__(self, resolve: Resolve, *stages: "Stage", metrics: "GatewayMetrics") -> None:
        """``resolve``: the first step, which a live recording also asks alone; ``stages``: the
        others, in their order, the last of which sends the request."""
        self.resolve = resolve
        self.stages: tuple["Stage", ...] = (resolve, *stages)
        self.metrics = metrics
        self._run: "Onward" = self._nothing_follows
        for stage in reversed(self.stages):
            self._run = functools.partial(stage, onward=self._run)

    @classmethod
    def of(cls, models: "Models", admission: "Admission", metrics: "GatewayMetrics",
           meters: "Meters", *, quota: Optional["QuotaGate"] = None,
           tenant_metrics: Optional["TenantMetrics"] = None) -> Pipeline:
        """The server's own: a new step is a class in ``stages/`` and its place here.

        ``meters``: each model's, for the cached tokens its replies report; ``quota``: tenancy's
        gate (``[tenants]``); None, and nobody is asked what they may use."""
        return cls(Resolve(models),
                   *((Quota(quota, tenant_metrics),) if quota is not None else ()),
                   Account(meters),
                   Dispatch(admission), metrics=metrics)

    async def __call__(self, call: "UpstreamCall") -> Forwarded:
        """``call`` sent to the model it names, which is loaded first where it does not run; the
        reply, with its place (told once a streamed one has ended).

        Raises:
            ~omnia_infer.core.errors.InferFailure: what a step refused it with. A model that has no
                place for it now (``NotNow``) answers with a ``Retry-After``.
        """
        exchange = Exchange(call, RequestContext.current())
        try:
            return await self._run(exchange)
        except NotNow as refusal:
            failure = refusal.failure(exchange.ref)
            self.metrics.refused(exchange.ref, failure.code)
            raise failure from refusal

    @staticmethod
    async def _nothing_follows(exchange: Exchange) -> Forwarded:
        raise RuntimeError("the pipeline's last step sends the request, and calls nobody")
