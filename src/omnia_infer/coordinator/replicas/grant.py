"""``PoolGrant``: a place in one of a pool's replicas, given in the coordinator's own process."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from omnia_infer.core.contracts.admission.grant import Grant, Outcome

if TYPE_CHECKING:
    from omnia_infer.coordinator.replicas.pool import ReplicaPool
    from omnia_infer.coordinator.replicas.replica import Replica
    from omnia_infer.coordinator.replicas.request_queue import RequestQueue


class PoolGrant(Grant):
    def __init__(self, pool: "ReplicaPool", replica: "Replica", queue: "RequestQueue",
                 predicted_tokens: Optional[int]) -> None:
        """``queue``: ``replica``'s room, where a slot was taken; ``predicted_tokens``: the cached
        prompt tokens a precise route predicted (D25)."""
        self.replica = replica
        self._pool, self._queue = pool, queue
        self.key = pool.run_key(replica)
        self.target = replica.target
        self.predicted_tokens = predicted_tokens
        self.resend_unsent = pool.resend_unsent
        self._streaming = False
        replica.touch()

    def settle(self, outcome: Outcome) -> None:
        """A streamed reply counts on its replica until it ends; a node's proxy is counted
        reached, or not; the replica's idle clock restarts."""
        self._streaming = outcome is Outcome.STREAMING
        if self._streaming:
            self.replica.streams += 1
        if self.target.proxied and outcome is not Outcome.FAILED:
            self.replica.answered(reached=outcome is not Outcome.UNREACHABLE)
        self.replica.touch()
        self._queue.free_slot(streaming=self._streaming)
        self._pool.changed()

    def stream_ended(self) -> None:
        if self._streaming:
            self._streaming = False
            self.replica.finish_stream()
