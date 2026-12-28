"""``LocalAgent``: this whole machine as one in-process node agent (§5.5, phase 1).

It owns the machine's device probes (and sets their ``exclusive`` flags), reports their
devices with each one's eligibility, and starts, stops and marks the replicas on it
(``SupervisingAgent``'s part), each run through its :class:`ReplicaHost`. Reads are live
in-process: one inventory is one probe read, as placement always made. An agent process
(``omnia-infer agent``) runs one over its own device, under ``AgentRuntime``.

Its engines' load is pulled on demand: each ready replica's ``gauges`` path is fetched on
loopback, through one HTTP client kept for the agent's life, and read into one shape (D12).
A run whose engine does not publish there (``404``, or ``501``: llama.cpp started with
``--no-slots``) is said once in the log and not asked again; its load stays unknown. Nothing
in the gateway renders it yet.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Coroutine,
    Iterable,
    MutableMapping,
    Optional,
)

import httpx

from omnia_infer.agent.kv.relay import KvRelay
from omnia_infer.core.contracts.agent.messages import (
    DeviceReport,
    LoadOrder,
    LoadSnapshot,
    ReplicaLoad,
    ReplicaState,
    SliceReport,
)
from omnia_infer.core.contracts.agent.supervising import (
    ReplicaHost,
    ReplicaProcess,
    SupervisingAgent,
)
from omnia_infer.core.contracts.engine.gauges import EngineLoad
from omnia_infer.core.devices import HiddenApps

if TYPE_CHECKING:
    from omnia_infer.core.devices import Device, DeviceProbe

_LOG = logging.getLogger(__name__)
#: An engine's answer that its gauges path is not there at all: not worth asking that run again.
_UNPUBLISHED = frozenset({404, 501})


class LocalAgent(SupervisingAgent):
    """The whole machine, in this process."""

    #: It ends with the coordinator: they are one process.
    can_drain: ClassVar[bool] = False

    #: How long one engine's gauges may take to answer before its load counts as unknown.
    scrape_timeout_seconds: ClassVar[float] = 2.0

    def __init__(self, probes: MutableMapping[str, "DeviceProbe"], host: ReplicaHost, *,
                 exclusive: bool = False, user_exclusive: bool = True,
                 processes: Callable[[], Iterable[ReplicaProcess]] = tuple,
                 agent_id: str = "local") -> None:
        """Keeps ``probes`` by reference (one slice each) and sets each probe's ``exclusive``
        (its busy signals waived) and ``user_exclusive`` (``[devices] exclusive``). ``host``:
        what starts a run on this machine. ``processes()`` lists every replica process on it, each
        time it is asked."""
        super().__init__(processes, agent_id)
        self._probes = probes
        self._host = host
        self._hidden = HiddenApps()
        #: Made on the first scrape, then reused (one connection pool, not one per heartbeat).
        self._client: Optional[httpx.AsyncClient] = None
        #: The runs (``(replica id, generation)``) whose engine publishes no gauges.
        self._unpublished: set[tuple[str, int]] = set()
        for probe in probes.values():
            probe.exclusive = exclusive
            probe.user_exclusive = user_exclusive

    # --- reads -------------------------------------------------------------------------------
    def slices(self) -> tuple[str, ...]:
        return tuple(self._probes)

    def inventory(self, slice_name: str) -> SliceReport:
        probe = self._probes[slice_name]
        devices = [self._with_own(d, probe) for d in probe.effective_devices()]
        return SliceReport(slice_name, tuple(DeviceReport(d, probe.eligibility(d))
                                             for d in devices))

    def _with_own(self, device: "Device", probe: "DeviceProbe") -> "Device":
        """``device`` with this server's own models counted as ours where the driver names them
        by an id this machine does not have."""
        running = sum(1 for r in self._processes()
                      if r.running and r.device is not None and r.device.id == device.id)
        hidden = probe.hidden_apps.get(device.id, frozenset())
        ours = self._hidden.ours(device.id, hidden, running, device.own_apps)
        if not ours:
            return device
        return dataclasses.replace(device, own_apps=device.own_apps + ours,
                                   foreign_apps=device.foreign_apps - ours)

    def kv_relay(self, publish: Callable[..., Any]) -> Coroutine[Any, Any, None]:
        return KvRelay(self.kv_runs, publish, agent_id=self.agent_id).run()

    def _host_for(self, order: LoadOrder) -> ReplicaHost:
        return self._host

    # --- engine load -------------------------------------------------------------------------
    async def engine_load(self) -> LoadSnapshot:
        """Every running replica's engine load: a ready one's read from its gauges, any other
        (still starting, or draining) unknown."""
        reports = [(replica, self._report(replica)) for replica in self._processes()]
        ready = [replica for replica, said in reports if said.state is ReplicaState.READY]
        self._unpublished &= {(r.replica_id, r.generation) for r in ready}
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.scrape_timeout_seconds)
        read = await asyncio.gather(*(self._scrape(self._client, r) for r in ready))
        loads = dict(zip((r.replica_id for r in ready), read, strict=True))
        return LoadSnapshot(self.agent_id, tuple(
            ReplicaLoad(said.replica_id, said.model, loads.get(said.replica_id, EngineLoad()))
            for _replica, said in reports if said.running))

    async def _scrape(self, client: httpx.AsyncClient, replica: ReplicaProcess) -> EngineLoad:
        """One replica's gauges, read; unknown when it publishes none, or does not answer
        200 in time. A run that answered its path is not there is not asked again."""
        gauges = getattr(replica.launch_spec, "gauges", None)
        run = (replica.replica_id, replica.generation)
        if gauges is None or not gauges.path or run in self._unpublished:
            return EngineLoad()
        try:
            response = await client.get(f"http://127.0.0.1:{replica.port}{gauges.path}")
        except httpx.HTTPError:
            return EngineLoad()
        if response.status_code in _UNPUBLISHED:
            self._unpublished.add(run)
            _LOG.info("[%s] its engine publishes no load at %s (%d); its load stays unknown",
                      replica.replica_id, gauges.path, response.status_code)
        if response.status_code != 200:
            return EngineLoad()
        return gauges.read(response.content)
