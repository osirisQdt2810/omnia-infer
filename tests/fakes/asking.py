"""One request made as the gateway makes it: a place asked for, the request sent there, the place
given back (``Dispatch``).

    to_pool   through a pool no manager holds, its seats the test's own (``place``, ``spare``)
    to_model  through a manager
    way       the pipeline of a server whose models are ``manager``'s
    way_to    the same, with a stand-in for its last step
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Mapping

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.admission import PoolAdmission
from omnia_infer.coordinator.metrics import ServingMetrics
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.gateway.metrics import GatewayMetrics
from omnia_infer.gateway.pipeline.exchange import Exchange, Stage, UpstreamCall
from omnia_infer.gateway.pipeline.pipeline import Pipeline
from omnia_infer.gateway.pipeline.stages.account import Account
from omnia_infer.gateway.pipeline.stages.dispatch import Dispatch
from omnia_infer.gateway.pipeline.stages.quota import Quota
from omnia_infer.gateway.pipeline.stages.resolve import ModelsHere, Resolve


class _OnePool(PoolAdmission):
    def __init__(self, pool: Any, place: Any, spare: Any) -> None:
        super().__init__(SimpleNamespace(  # type: ignore[arg-type]
            pool=lambda _ref: pool,
            admit=lambda _ref, request, flow: pool.admit(place, spare, request, flow)))


async def to_pool(pool: Any, place: Any, method: str, path: str, body: bytes,
                  headers: Mapping[str, str], *, spare: Any = None, flow: Any = None) -> tuple:
    """``(the reply, the replica it came from)``."""
    return await _sent(_OnePool(pool, place, spare), ModelRef(pool.model_id, Mode.GPU),
                       UpstreamCall("text", method, path, body, headers), flow)


async def to_model(manager: Any, ref: ModelRef, method: str, path: str, body: bytes,
                   headers: Mapping[str, str], *, flow: Any = None) -> tuple:
    """``(the reply, the replica it came from)``."""
    return await _sent(manager.admission, ref, UpstreamCall("text", method, path, body, headers),
                       flow)


async def _sent(admission: PoolAdmission, ref: ModelRef, call: UpstreamCall, flow: Any) -> tuple:
    exchange = Exchange(call, flow=flow)
    exchange.ref = ref
    forwarded = await Dispatch(admission)(exchange)
    return forwarded.response, forwarded.grant.replica  # type: ignore[attr-defined]


def way(manager: Any, directory: Any, metrics: Any, **tenancy: Any) -> Pipeline:
    """``directory``: which model a request means; ``metrics``: the gateway's own."""
    return Pipeline.of(ModelsHere(directory), manager.admission, metrics, manager._metrics,
                       **tenancy)


def way_to(last: Stage, directory: Any, metrics: Any = None, meters: Any = None, *,
           quota: Any = None, tenant_metrics: Any = None) -> Pipeline:
    registry = MetricRegistry()
    return Pipeline(Resolve(ModelsHere(directory)),
                    *((Quota(quota, tenant_metrics),) if quota is not None else ()),
                    Account(meters or ServingMetrics(registry)), last,
                    metrics=metrics or GatewayMetrics(registry, "test"))
