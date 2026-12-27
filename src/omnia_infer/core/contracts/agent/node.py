"""``NodeAgent``: the coordinator's one door to a node's devices and model processes (§5.2,
"coordinator decides, agent does").

Reads are snapshots that never wait on the network: the coordinator plans from them within one
step, with no await in between. Commands are async, except ``drain``/``undrain``, which are
one-way: a remote agent queues them on its channel and nobody awaits them (D2). Every message
is a value of :mod:`~omnia_infer.core.contracts.agent.messages`, so the same calls can cross a
process boundary (D10). Implementations: ``LocalAgent`` (in-process, phase 1) and ``RemoteAgent``
(every agent process of this host, phase 2), both on ``SupervisingAgent``; tests have a
``FakeAgent``.

Holds: ``UnknownReplica``, ``ReplicaStartFailed``, ``AgentLost``, ``PortTaken``,
``NotForwarded``, ``NodeAgent``.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Coroutine, Mapping, Optional

if TYPE_CHECKING:
    from omnia_infer.core.contracts.agent.messages import (
        LoadOrder,
        LoadSnapshot,
        ReplicaReport,
        SliceReport,
    )
    from omnia_infer.core.contracts.engine.gauges import EngineLoad
    from omnia_infer.core.devices import Device


class UnknownReplica(LookupError):
    """The agent supervises no replica of that id (its model was removed meanwhile)."""


class ReplicaStartFailed(RuntimeError):
    """A replica did not come up, on whichever agent; the message says why."""


class AgentLost(ReplicaStartFailed):
    """The agent the replica was ordered to went away (its process exited, or its lease
    expired) before the replica was ready: nothing of the request had started, so it is safe
    to try again elsewhere."""


class PortTaken(ReplicaStartFailed):
    """The loopback port a run was ordered on is taken where it was to start (on another
    machine the coordinator cannot see which are free): nothing was started, and another port
    may do."""


class NotForwarded(ConnectionError):
    """A request reached no engine: the node's proxy could not be reached, or said so
    (``X-Omnia-Unsent``). Safe to send again, as a refused loopback connection is."""


class NodeAgent(abc.ABC):
    #: Whether an agent of it may be told to stop while the coordinator goes on (:meth:`draining`).
    can_drain: ClassVar[bool] = True

    def kv_relay(self, publish: Callable[..., Any]) -> Optional[Coroutine[Any, Any, None]]:
        """What passes its engines' KV events to ``publish`` for as long as it runs; None where its
        agents send theirs themselves, over the control listener."""
        return None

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

    def accepts(self, engine: str, model: str,
                mode: str) -> Optional[Callable[["Device"], bool]]:
        """Which of its devices may run ``model`` on ``engine`` in ``mode``: a filter for
        placement, or None for every one (a machine that holds all it serves)."""
        return None

    def draining(self) -> frozenset[str]:
        """The ids of its devices whose agent is draining (told to stop, 1.0): their replicas
        are retired, nothing new is placed there. None in one process."""
        return frozenset()

    def host_ram_free(self, device: "Device") -> Optional[int]:
        """System RAM free now, in MiB, on ``device``'s machine, as its CPU slice reports it;
        None when it cannot be read."""
        if "cpu" not in self.slices():
            return None
        host = next((d.device for d in self.inventory("cpu").devices
                     if d.device.node == device.node), None)
        return host.free_mib if host is not None and host.memory_known else None

    @abc.abstractmethod
    def replicas(self) -> tuple[ReplicaReport, ...]:
        """Every replica it supervises, running or not."""

    @abc.abstractmethod
    async def engine_load(self) -> LoadSnapshot:
        """Each running replica's load as its engine reports it; unknown where it does not."""

    def last_loads(self) -> Mapping[str, "EngineLoad"]:
        """Each replica's engine load as last reported, by replica id, without asking the
        engines (the route table's gauges); none for an agent that keeps none."""
        return {}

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
