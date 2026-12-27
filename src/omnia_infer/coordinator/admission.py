"""``PoolAdmission``: the coordinator's door. Every request's place is given here: a one-process
gateway asks (``Admission``), and so does the end of the line a gateway worker asks over
(``AdmissionBroker``), so one router, one waiting room a replica and one KV index decide for all.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, ClassVar, Optional

from omnia_infer.coordinator.replicas.pool import Unsent
from omnia_infer.core.contracts.admission.grant import Admission, Ask
from omnia_infer.core.contracts.admission.refusals import LoadTimeout
from omnia_infer.core.telemetry import RequestContext
from omnia_infer.router.request import RouteRequest

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.coordinator.model_manager import ModelManager
    from omnia_infer.coordinator.replicas.grant import PoolGrant
    from omnia_infer.core.contracts.admission.flow import Flow
    from omnia_infer.core.contracts.gateway.messages import PromptInput
    from omnia_infer.core.contracts.routing.digest import RouteDigest

_LOG = logging.getLogger(__name__)


class PoolAdmission(Admission):
    #: The pause before a request whose replica was lost is given a place again.
    resend_pause_seconds: ClassVar[float] = 0.1

    def __init__(self, manager: "ModelManager") -> None:
        self._manager = manager

    def wait_seconds(self, ref: "ModelRef") -> float:
        return self._manager.pool(ref).load_wait_seconds

    async def admit(self, ask: Ask) -> "PoolGrant":
        pool = self._manager.pool(ask.ref)
        request = await pool.keyed(pool.read(ask.body, ask.headers), ask.path, ask.body)
        grant = await self._placed(ask.ref, request, ask.flow, ask.wait_seconds)
        context = RequestContext.current()
        if context is not None and request is not None and grant.predicted_tokens is not None:
            context.note_prefix(grant.predicted_tokens, request.prompt_tokens)
        return grant

    async def admit_read(self, ref: "ModelRef", digest: Optional["RouteDigest"],
                         prompt: Optional["PromptInput"], flow: Optional["Flow"],
                         wait_seconds: float) -> "PoolGrant":
        """:meth:`admit` for a request that a gateway worker has read: ``digest``, what the router
        needs of it, and ``prompt``, where it is to be keyed: here, as one process keys it (D31)."""
        request = RouteRequest.of_digest(digest) if digest is not None else None
        if prompt is not None and request is not None and not request.blocks:
            request = await self._manager.pool(ref).keyed(
                request, prompt.path, prompt.body.encode("utf-8", "surrogatepass"))
        return await self._placed(ref, request, flow, wait_seconds)

    async def _placed(self, ref: "ModelRef", request: Optional[RouteRequest],
                      flow: Optional["Flow"], wait_seconds: float) -> "PoolGrant":
        """A place; once more, until the wait is over, when its replica was lost first (agent
        processes)."""
        pool = self._manager.pool(ref)
        loop = asyncio.get_running_loop()
        wait = wait_seconds or pool.load_wait_seconds
        deadline = loop.time() + wait
        while True:
            try:
                return await self._manager.admit(ref, request, flow)
            except Unsent as exc:
                if loop.time() + self.resend_pause_seconds >= deadline:
                    raise LoadTimeout(f"{ref.id!r} could not take the request within "
                                      f"{pool.load_wait_seconds:.0f}s: {exc}") from exc
                _LOG.info("[%s] a request that was not sent is sent again: %s", ref.id, exc)
                await asyncio.sleep(self.resend_pause_seconds)
