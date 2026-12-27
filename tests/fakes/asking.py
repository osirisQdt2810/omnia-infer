"""One request made as the gateway makes it: a place asked for, the request sent there, the place
given back (``Dispatch``).

    to_pool   through a pool no manager holds, its seats the test's own (``place``, ``spare``)
    to_model  through a manager
    service   what the ``/v1`` routes call, over a manager
    over      the same, over a stand-in for the dispatch
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Mapping

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.admission import PoolAdmission
from omnia_infer.coordinator.metrics import ServingMetrics
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.gateway.metrics import GatewayMetrics
from omnia_infer.gateway.pipeline.dispatch import Dispatch
from omnia_infer.gateway.pipeline.inference import InferenceService, ModelResolver


class _OnePool(PoolAdmission):
    def __init__(self, pool: Any, place: Any, spare: Any) -> None:
        super().__init__(SimpleNamespace(  # type: ignore[arg-type]
            pool=lambda _ref: pool,
            admit=lambda _ref, request, flow: pool.admit(place, spare, request, flow)))


async def to_pool(pool: Any, place: Any, method: str, path: str, body: bytes,
                  headers: Mapping[str, str], *, spare: Any = None, flow: Any = None) -> tuple:
    """``(the reply, the replica it came from)``."""
    response, grant = await Dispatch(_OnePool(pool, place, spare)).forward(
        ModelRef(pool.model_id, Mode.GPU), method, path, body, headers, flow=flow)
    return response, grant.replica  # type: ignore[attr-defined]


async def to_model(manager: Any, ref: ModelRef, method: str, path: str, body: bytes,
                   headers: Mapping[str, str], *, flow: Any = None) -> tuple:
    """``(the reply, the replica it came from)``."""
    response, grant = await Dispatch(manager.admission).forward(ref, method, path, body, headers,
                                                                flow=flow)
    return response, grant.replica


def service(manager: Any, directory: Any, metrics: Any, **tenancy: Any) -> InferenceService:
    """``directory``: which model a request means; ``metrics``: the gateway's own."""
    return over(Dispatch(manager.admission), directory, metrics, manager._metrics, **tenancy)


def over(dispatch: Any, directory: Any, metrics: Any = None, meters: Any = None,
         **tenancy: Any) -> InferenceService:
    registry = MetricRegistry()
    return InferenceService(dispatch, ModelResolver(directory),
                            metrics or GatewayMetrics(registry, "test"),
                            meters or ServingMetrics(registry), **tenancy)
