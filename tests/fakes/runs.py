"""What stands in for engines' processes in tests.

    FakeRun     a replica's run with nothing behind it: up until ``code`` is set
    FakeHost    starts them where a node agent would start an engine
    SeatByHand  a seat with no agent: what takes it starts on this machine
    serves      has a replica run, its requests going to a port where a test answers
"""

from __future__ import annotations

import asyncio
import collections
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from omnia_infer.agent.processes.engine_process import ProcessHost
from omnia_infer.coordinator.placement.placement import Seat
from omnia_infer.core.contracts.agent.messages import LoadOrder
from omnia_infer.core.contracts.agent.supervising import ReplicaRun
from omnia_infer.core.devices import Device

ORDER = LoadOrder("fake#1", Device("cpu", 0, "CPU", 0), model="fake", generation=1)


def open_gate() -> asyncio.Event:
    gate = asyncio.Event()
    gate.set()
    return gate


class FakeRun(ReplicaRun):
    def __init__(self, order: LoadOrder = ORDER, *, target: Any = None) -> None:
        super().__init__(order)
        self.target = target
        self.code: Optional[int] = None

    def poll(self) -> Optional[int]:
        return self.code

    async def spawned(self) -> None: ...

    async def ready(self) -> None: ...

    def terminate(self) -> None:
        self.code = 0

    def kill(self) -> None:
        self.code = -9

    async def exited(self, within: float) -> bool:
        return True

    async def gone(self, within: float) -> bool:
        return True


class FakeHost:
    """A ``ReplicaHost``: a run is launched at once, and ready when its model's ``ready`` gate is
    open (each starts open; :meth:`hold` closes one). Remembers its orders, and the models it was
    told to stop, in order."""

    def __init__(self) -> None:
        self.orders: list[LoadOrder] = []
        self.stopped: list[str] = []
        self.ready: dict[str, asyncio.Event] = collections.defaultdict(open_gate)

    def start(self, order: LoadOrder, launch: Any) -> FakeRun:
        self.orders.append(order)
        return _HostedRun(order, self)

    def hold(self, model: str) -> None:
        self.ready[model] = asyncio.Event()


class _HostedRun(FakeRun):
    def __init__(self, order: LoadOrder, host: FakeHost) -> None:
        super().__init__(order)
        self._host = host

    async def ready(self) -> None:
        await self._host.ready[self.order.model].wait()

    def terminate(self) -> None:
        self._host.stopped.append(self.order.model)
        super().terminate()


class SeatByHand(Seat):
    def __init__(self, device: Device, offload: float = 0.0,
                 release: Optional[Callable[[], None]] = None) -> None:
        super().__init__(device, None, offload, release)  # type: ignore[arg-type]

    async def take(self, replica: Any) -> None:
        await replica.load(ProcessHost(Path(tempfile.gettempdir())), self.device,
                           offload=self.offload, launched=self.release)


def serves(replica: Any, port: int = 0) -> FakeRun:
    """``replica`` runs, and is ready; its requests go to ``port``."""
    run = FakeRun(LoadOrder(replica.replica_id, ORDER.device, model=replica.model_id, port=port))
    replica._run, replica.port = run, port
    return run
