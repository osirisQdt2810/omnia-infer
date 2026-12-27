"""``KvFeed``: the coordinator's side of the KV events (``omnia.kv.v1``, D25): each run's events,
relayed by its agent (in process, or over the control listener), applied to the KV block index
of the pool that runs it, so its router reads what the engine holds.

A run is found by its replica id and generation among the pools' workers; one no pool runs (a
run already ended, or another coordinator's) is counted and ignored. A node's credential
reaches only the replicas on that node, and this host's only those on this host. Every event
is counted in ``omnia_infer_kv_events_total`` (``KvMetrics``, made at the first one).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, ClassVar, Iterable, Optional

from omnia_infer.inference.engines.kv.events import KvAck, KvEventBatch, ReplicaKvEvents
from omnia_infer.inference.engines.kv.keys import BlockKeys

if TYPE_CHECKING:
    from omnia_infer.inference.serving.metrics import KvMetrics
    from omnia_infer.inference.serving.replicas.pool import WorkerPool
    from omnia_infer.inference.serving.routing.kv_index import KvBlockIndex

_LOG = logging.getLogger(__name__)


class KvFeed:
    """Applies batches of KV events to the pools' indexes. Synchronous inside: a batch is
    applied whole between two routes."""

    #: Unknown runs remembered (so each is logged once), at most.
    MAX_UNKNOWN: ClassVar[int] = 1024

    def __init__(self, pools: Callable[[], Iterable["WorkerPool"]],
                 metrics: Optional["KvMetrics"] = None) -> None:
        self._pools = pools
        self.metrics = metrics
        #: Runs whose events came for no pool, once each in the log.
        self._unknown: set[str] = set()

    def sizes(self) -> list[tuple[str, int]]:
        """Each model's blocks held now (``omnia_infer_kv_index_blocks``)."""
        totals: dict[str, int] = {}
        for pool in self._pools():
            totals[pool.model_id] = totals.get(pool.model_id, 0) + len(pool.chooser.memory.kv)
        return sorted(totals.items())

    async def publish(self, batch: KvEventBatch, *, node: str = "") -> KvAck:
        """Apply ``batch``: its runs on ``node`` ("" for this host), in order."""
        for run in batch.replicas:
            found = self._find(run, node)
            if found is None:
                # Counted under a model a pool here serves, never a name the caller made up.
                known = {pool.model_id for pool in self._pools()}
                self._record(run.model if run.model in known else "", "unknown", 1)
                if run.key not in self._unknown:
                    if len(self._unknown) >= self.MAX_UNKNOWN:
                        self._unknown.clear()
                    self._unknown.add(run.key)
                    _LOG.info("KV events for %s, which no pool here runs; ignored", run.key)
                continue
            model, index = found
            self.apply(index, run, model)
        return KvAck()

    def apply(self, index: "KvBlockIndex", run: ReplicaKvEvents, model: str) -> None:
        """One run's events, in order, on its pool's ``index``. A key that is not 16 hex
        digits ends the run's batch with a reset, as a lost message would."""
        key = run.key
        if run.reset:
            index.reset(key, run.block_tokens)
            self._record(model, "reset", 1)
        self._record(model, "dropped", run.dropped)
        try:
            for event in run.events:
                if event.stored is not None:
                    blocks = BlockKeys.parse_packed(event.stored.keys)
                    index.stored(key, blocks, event.stored.medium.value, run.block_tokens)
                    self._record(model, "stored", len(event.stored.keys))
                elif event.removed is not None:
                    blocks = BlockKeys.parse_packed(event.removed.keys)
                    index.removed(key, blocks, event.removed.medium.value)
                    self._record(model, "removed", len(event.removed.keys))
                elif event.cleared is not None:
                    index.cleared(key)
                    self._record(model, "cleared", 1)
        except ValueError as exc:
            _LOG.info("[%s] an unreadable KV event: %s; its index starts again", key, exc)
            index.reset(key, run.block_tokens)

    def _find(self, run: ReplicaKvEvents, node: str) -> Optional[tuple[str, "KvBlockIndex"]]:
        """The model and index of the pool running ``run`` on ``node``."""
        for pool in self._pools():
            for worker in pool.workers:
                device = worker.device
                if (worker.replica_id == run.replica_id and worker.generation == run.generation
                        and device is not None and device.node == node):
                    return pool.model_id, pool.chooser.memory.kv
        return None

    def _record(self, model: str, kind: str, count: int) -> None:
        if self.metrics is not None and count:
            self.metrics.record(model, kind, count)
