"""``NodeAgent``: the coordinator's one door to a node's devices and model processes (§5.2,
"coordinator decides, agent does").

Reads are snapshots that never wait on the network: the coordinator plans from them within one
step, with no await in between. Commands are async, except ``drain``/``undrain``, which are
one-way: a remote agent queues them on its channel and nobody awaits them (D2). Every message
is a value of :mod:`~omnia_infer.inference.agents.messages`, so the same calls can cross a
process boundary (D10). Implementations: ``LocalAgent`` (in-process, phase 1) and ``RemoteAgent``
(every agent process of this host, phase 2), both on ``SupervisingAgent``; tests have a
``FakeAgent``.

Holds: ``UnknownReplica``, ``ReplicaStartFailed``, ``AgentLost``, ``NodeAgent``.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from omnia_infer.inference.agents.messages import (
        LoadOrder,
        LoadSnapshot,
        ReplicaReport,
        SliceReport,
    )


class UnknownReplica(LookupError):
    """The agent supervises no replica of that id (its model was removed meanwhile)."""


class ReplicaStartFailed(RuntimeError):
    """A replica did not come up, on whichever agent; the message says why."""


class AgentLost(ReplicaStartFailed):
    """The agent the replica was ordered to went away (its process exited, or its lease
    expired) before the replica was ready: nothing of the request had started, so it is safe
    to try again elsewhere."""


class NodeAgent(abc.ABC):
    """One node's devices and the replicas it runs on them, as the coordinator sees them."""

    @property
    @abc.abstractmethod
    def agent_id(self) -> str:
        """Stable for the agent's life: ``local`` for the in-process one."""

    @abc.abstractmethod
    def slices(self) -> tuple[str, ...]:
        """The names of its slices (one per device probe today)."""

    @abc.abstractmethod
    def inventory(self, slice_name: str) -> SliceReport:
        """The devices of ``slice_name`` now, each with its eligibility.

        Raises:
            KeyError: it has no such slice.
            DeviceError: the devices could not be read.
        """

    @abc.abstractmethod
    def replicas(self) -> tuple[ReplicaReport, ...]:
        """Every replica it supervises, running or not."""

    @abc.abstractmethod
    async def engine_load(self) -> LoadSnapshot:
        """Each running replica's load as its engine reports it; unknown where it does not."""

    @abc.abstractmethod
    async def load(self, order: LoadOrder, *,
                   launched: Optional[Callable[[], None]] = None) -> ReplicaReport:
        """Start the replica on ``order.device`` and wait until it is ready; ``launched()``
        once its process exists (placement's turn may then pass to the next load).

        Raises:
            UnknownReplica: it supervises no such replica.
            ReplicaStartFailed, InsufficientMemory, DevicesInUse, asyncio.CancelledError: the
                replica's own start failures, unchanged; ``AgentLost`` when its agent went
                away first.
        """

    @abc.abstractmethod
    async def unload(self, replica_id: str, reason: str) -> None:
        """Stop the replica; returns once nothing of it is left. Idempotent, and a no-op for
        an id it does not know."""

    @abc.abstractmethod
    def drain(self, replica_id: str) -> None:
        """Mark the replica draining: it is about to give its device to a waiting load.
        Idempotent."""

    @abc.abstractmethod
    def undrain(self, replica_id: str) -> None:
        """Clear the mark :meth:`drain` set. Idempotent."""
