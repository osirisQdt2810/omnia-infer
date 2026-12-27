"""``Dispatch``: a request to the engine: a place asked for (``Admission``), the request sent there,
the place given back with what became of it. The same in one process and in a gateway worker: only
who gives the place differs.

A request that never reached its engine is asked for and sent again, where its grant allows it
(agent processes), until its model's wait is over. One that an engine may have read never is.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import TYPE_CHECKING, ClassVar, Mapping, Optional

from omnia_infer.core.contracts.admission.grant import Ask, Outcome
from omnia_infer.core.contracts.admission.refusals import LoadTimeout
from omnia_infer.gateway.pipeline.forwarding.sender import NotDelivered, ReplicaSender

if TYPE_CHECKING:
    import httpx

    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.core.contracts.admission.flow import Flow
    from omnia_infer.core.contracts.admission.grant import Admission, Grant

_LOG = logging.getLogger(__name__)


class Dispatch:
    #: The pause before a request that was not sent is sent again.
    resend_pause_seconds: ClassVar[float] = 0.1

    def __init__(self, admission: "Admission") -> None:
        self._admission = admission

    async def forward(self, ref: "ModelRef", method: str, path: str, body: bytes,
                      headers: Mapping[str, str], *, flow: Optional["Flow"] = None,
                      ) -> tuple["httpx.Response", "Grant"]:
        """The reply, and its place: told once a streamed one has ended. ``flow``: who the
        request is for (tenancy).

        Raises:
            NotNow: there is no place for it now, or it could not be sent in time.
            KeyError: nobody knows its model.
            httpx.HTTPError: the send failed once it may have reached the engine.
        """
        loop = asyncio.get_running_loop()
        began, ask = loop.time(), Ask(ref, path, body, headers, flow)
        while True:
            grant, outcome = await self._admission.admit(ask), Outcome.FAILED
            try:
                response = await ReplicaSender.send(grant.target, ref.id, method, path, body,
                                                    headers)
                outcome = (Outcome.STREAMING if ReplicaSender.streams(response)
                           else Outcome.DONE)
                return response, grant
            except NotDelivered as exc:
                outcome = Outcome.UNREACHABLE if exc.unreachable else Outcome.UNSENT
                if not grant.resend_unsent:
                    raise (exc.__cause__ or exc) from None
                unsent = exc
            finally:
                grant.settle(outcome)
            wait = self._admission.wait_seconds(ref)
            why = f"{grant.key.rpartition('/')[0]} refused it: {unsent}"
            if loop.time() + self.resend_pause_seconds >= began + wait:
                raise LoadTimeout(f"{ref.id!r} could not take the request within "
                                  f"{wait:.0f}s: {why}") from unsent
            _LOG.info("[%s] a request that was not sent is sent again: %s", ref.id, why)
            await asyncio.sleep(self.resend_pause_seconds)
            ask = dataclasses.replace(ask, wait_seconds=max(0.001, began + wait - loop.time()))
