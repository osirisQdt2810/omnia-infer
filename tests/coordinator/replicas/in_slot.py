"""``in_slot``: a slot of a ``RequestQueue`` held for as long as a block runs."""

from __future__ import annotations

import contextlib
from typing import AsyncIterator, Optional

from omnia_infer.coordinator.replicas.request_queue import RequestQueue
from omnia_infer.core.contracts.admission.flow import Flow


class Held:
    streaming = False

    def keep(self) -> None:
        """Its reply is a stream."""
        self.streaming = True


@contextlib.asynccontextmanager
async def in_slot(queue: RequestQueue, flow: Optional[Flow] = None) -> AsyncIterator[Held]:
    held = Held()
    await queue.take_slot(flow)
    try:
        yield held
    finally:
        queue.free_slot(streaming=held.streaming)
