"""``TableResolver``: where a gateway worker process resolves a request's model and mode (a
``RequestResolver``, 0.18): from its route table when the table proves the answer, else by
asking the supervisor (``Resolve``), whose ``ModelResolver`` answers exactly as one process
would. It never answers differently; it only asks.

The table proves an answer when the request names a model and: names a mode too, and the table
has that model's row in that mode; or names none, and a row of the model has a READY replica,
the CPU's first, with no CPU row still starting (one process answers a model running in a mode
with that mode, the CPU's first). The row's kind must be the request's. Anything else (no model
named, a model the table does not list, a row whose kind differs) is asked. A pool the table
lists needs no ensuring; any other is ensured by the supervisor (``Ensure``).

Holds: ``RemoteFailure`` (a refusal the supervisor raised, answered as it raised it),
``SupervisorFailure`` (a call it failed on) and ``TableResolver``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.errors import InferFailure
from omnia_infer.inference.serving.routing.table.routes import RouteState
from omnia_infer.server.services.inference import ModelResolver, UpstreamCall

if TYPE_CHECKING:
    from omnia_infer.inference.serving.gateway.channel import AdmissionChannel
    from omnia_infer.inference.serving.gateway.messages import Failure
    from omnia_infer.inference.serving.routing.table.routes import ModelRoutes
    from omnia_infer.inference.serving.routing.table.source import RouteTableSource


class RemoteFailure(InferFailure):
    """A refusal the supervisor raised for a worker's request: its code, status, extra fields
    and ``Retry-After`` as raised, so the worker's answer is byte for byte the one-process
    one."""

    def __init__(self, failure: "Failure") -> None:
        super().__init__(failure.message, **{label.name: label.value
                                             for label in failure.extra})
        self.code = failure.code
        self._status = failure.status
        if failure.retry_after is not None:
            self.retry_after = failure.retry_after

    @property
    def status(self) -> int:
        return self._status


class SupervisorFailure(RuntimeError):
    """The supervisor failed on a worker's call with no error code (the worker answers 500)."""


class TableResolver:
    """Resolves from the route table when it proves the answer, else asks the supervisor."""

    def __init__(self, routes: "RouteTableSource", channel: "AdmissionChannel") -> None:
        self._routes = routes
        self._channel = channel

    async def resolve(self, kind: str, call: UpstreamCall) -> ModelRef:
        """The model and mode ``call`` runs on.

        Raises:
            BadRequest: the mode header is neither ``cpu`` nor ``gpu``.
            RemoteFailure: the supervisor's resolver refused it.
            SupervisorFailure: the supervisor failed on it.
        """
        headers = {k.lower(): v for k, v in call.headers.items()}
        model_id = ModelResolver.requested_model(call.body, headers.get("content-type", ""))
        mode = ModelResolver.requested_mode(headers)
        ref = self.from_table(kind, model_id, mode)
        if ref is not None:
            return ref
        resolved = await self._channel.resolve(kind, model_id, mode.value if mode else "")
        self._raise(resolved.error)
        return ModelRef(resolved.model, Mode(resolved.mode))

    async def ensure(self, ref: ModelRef) -> None:
        """Nothing for a pool the table lists; any other ensured by the supervisor.

        Raises:
            RemoteFailure: it cannot run as configured.
            SupervisorFailure: the supervisor failed on it.
        """
        if self._routes.routes(ref) is not None:
            return
        ensured = await self._channel.ensure(ref.id, ref.mode.value)
        self._raise(ensured.error)

    def from_table(self, kind: str, model_id: str, mode: Optional[Mode]) -> Optional[ModelRef]:
        """The answer the table proves; None when it proves none."""
        if not model_id:
            return None
        if mode is not None:
            ref = ModelRef(model_id, mode)
            return ref if self._fits(self._routes.routes(ref), kind) else None
        for candidate in Mode:  # the CPU's first, as one process prefers a running mode
            ref = ModelRef(model_id, candidate)
            row = self._routes.routes(ref)
            if row is None:
                continue
            if any(r.state is RouteState.READY for r in row.replicas):
                return ref if self._fits(row, kind) else None
            if row.replicas:
                return None  # a replica still starting: running or not, only it can say
        return None

    @staticmethod
    def _fits(row: Optional["ModelRoutes"], kind: str) -> bool:
        return row is not None and (not kind or row.kind == kind)

    @staticmethod
    def _raise(failure: Optional["Failure"]) -> None:
        if failure is None:
            return
        if not failure.code:
            raise SupervisorFailure(failure.message)
        raise RemoteFailure(failure)
