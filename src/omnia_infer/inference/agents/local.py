"""``LocalAgent``: this whole machine as one in-process node agent (§5.5, phase 1).

It owns the machine's device probes (and sets their ``exclusive`` flags), reports their
devices with each one's eligibility, and starts, stops and marks the replica processes on it
(``SupervisingAgent``'s part). It supervises those through the ``ReplicaProcess`` protocol,
which the serving layer's ``Worker`` satisfies; it never imports serving. Reads are live
in-process: one inventory is one probe read, as placement always made. An agent process
(``omnia-infer agent``) runs one over its own device, under ``AgentRuntime``.

Its engines' load is pulled on demand: each ready replica's ``gauges`` path is fetched on
loopback and read into one shape (D12). Nothing in the gateway renders it yet.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Callable, ClassVar, Iterable, MutableMapping

import httpx

from omnia_infer.inference.agents.messages import (
    DeviceReport,
    LoadOrder,
    LoadSnapshot,
    ReplicaLoad,
    ReplicaState,
    SliceReport,
)
from omnia_infer.inference.agents.supervisor import ReplicaProcess, SupervisingAgent
from omnia_infer.inference.engines.gauges import EngineLoad

if TYPE_CHECKING:
    from omnia_infer.devices import DeviceProbe


class LocalAgent(SupervisingAgent):
    """The whole machine, in this process."""

    #: How long one engine's gauges may take to answer before its load counts as unknown.
    scrape_timeout_seconds: ClassVar[float] = 2.0

    def __init__(self, probes: MutableMapping[str, "DeviceProbe"], *, exclusive: bool = False,
                 user_exclusive: bool = True,
                 workers: Callable[[], Iterable[ReplicaProcess]] = tuple,
                 agent_id: str = "local") -> None:
        """Keeps ``probes`` by reference (one slice each) and sets each probe's ``exclusive``
        (its busy signals waived) and ``user_exclusive`` (``[devices] exclusive``).
        ``workers()`` lists every replica process on this machine, each time it is asked."""
        super().__init__(workers, agent_id)
        self._probes = probes
        for probe in probes.values():
            probe.exclusive = exclusive
            probe.user_exclusive = user_exclusive

    # --- reads -------------------------------------------------------------------------------
    def slices(self) -> tuple[str, ...]:
        return tuple(self._probes)

    def inventory(self, slice_name: str) -> SliceReport:
        probe = self._probes[slice_name]
        return SliceReport(slice_name, tuple(DeviceReport(d, probe.eligibility(d))
                                             for d in probe.effective_devices()))

    def _host_for(self, order: LoadOrder) -> None:
        """Every replica of this machine starts itself, in this process."""
        return None

    # --- engine load -------------------------------------------------------------------------
    async def engine_load(self) -> LoadSnapshot:
        """Every running replica's engine load: a ready one's read from its gauges, any other
        (still starting, or draining) unknown."""
        reports = [(w, self._report(w)) for w in self._workers()]
        ready = [w for w, r in reports if r.state is ReplicaState.READY]
        async with httpx.AsyncClient(timeout=self.scrape_timeout_seconds) as client:
            read = await asyncio.gather(*(self._scrape(client, w) for w in ready))
        loads = dict(zip((w.replica_id for w in ready), read, strict=True))
        return LoadSnapshot(self.agent_id, tuple(
            ReplicaLoad(r.replica_id, r.model, loads.get(r.replica_id, EngineLoad()))
            for _w, r in reports if r.running))

    @staticmethod
    async def _scrape(client: httpx.AsyncClient, worker: ReplicaProcess) -> EngineLoad:
        """One replica's gauges, read; unknown when it publishes none, or does not answer
        200 in time."""
        gauges = getattr(worker.launch_spec, "gauges", None)
        if gauges is None or not gauges.path:
            return EngineLoad()
        try:
            response = await client.get(f"http://127.0.0.1:{worker.port}{gauges.path}")
        except httpx.HTTPError:
            return EngineLoad()
        if response.status_code != 200:
            return EngineLoad()
        return gauges.read(response.content)

