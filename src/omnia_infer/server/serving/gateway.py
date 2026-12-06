"""What the gateway serves right now, and changing it without a restart.

:class:`Gateway` holds the config, the device probe, the runtime settings and the
:class:`~omnia_infer.server.serving.manager.ModelManager` built from them. Every request runs
inside :meth:`Gateway.using`, which counts it; :meth:`Gateway.reconfigure` swaps in a new config
(a mode or models chosen through the setup API) once the requests in flight are done. Requests
that arrive during a swap wait for it, then reach the new models. A streamed reply is counted
until its headers are sent, so a swap may cut a long stream short.

A managed home whose GPU cannot be probed (its driver gone) is served on the CPU probe instead,
with the reason in :attr:`Gateway.mode_error`: the HTTP API stays reachable, so a client can
switch the home back to CPU mode. A config written by hand still fails at startup, as before.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import AsyncIterator, Callable, ClassVar, Optional

from omnia_infer.config import AppConfig
from omnia_infer.devices import DeviceError, DeviceProbe, detect
from omnia_infer.engines import EngineBusy
from omnia_infer.server.serving.manager import ModelManager
from omnia_infer.server.settings import RuntimeSettings


class DrainTimeout(EngineBusy):
    """Requests were still in flight when the drain ran out; nothing was swapped."""


class Gateway:
    """The config, probe and models being served, swapped whole by :meth:`reconfigure`."""

    #: How long a swap waits for the requests in flight to finish.
    drain_timeout_seconds: ClassVar[float] = 300.0
    #: How often a waiting swap, or a request waiting for one, looks again.
    poll_seconds: ClassVar[float] = 0.05

    def __init__(self, config: AppConfig, probe: Optional[DeviceProbe] = None,
                 settings: Optional[RuntimeSettings] = None, *,
                 probe_factory: Optional[Callable[[str], DeviceProbe]] = None) -> None:
        #: The probe a config's ``[devices] probe`` names: :func:`detect`, unless a test says.
        self._probe_factory = probe_factory or (lambda name: detect(name))
        #: Why the configured mode is not being served (the CPU is, instead), or None.
        self.mode_error: Optional[dict] = None
        self.config = config
        self.settings = settings or RuntimeSettings.from_config(config)
        self._manager = ModelManager(config, probe or self._probe_for(config), self.settings,
                                     probe_factory=self._probe_factory)
        self._in_flight = 0
        self._swapping = False
        self._lock = asyncio.Lock()

    @property
    def manager(self) -> ModelManager:
        return self._manager

    @property
    def probe(self) -> DeviceProbe:
        return self._manager.probe

    @property
    def mode(self) -> str:
        """The mode of the config's own probe: ``cpu`` on the CPU's, ``gpu`` on any other (a
        model may name another, see :class:`ModelManager`)."""
        return "cpu" if type(self.probe).registry_name == "cpu" else "gpu"

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def _probe_for(self, config: AppConfig) -> DeviceProbe:
        """The probe ``config`` names; for a managed home whose GPU cannot be probed, the CPU's,
        with the reason kept in :attr:`mode_error`.

        Raises:
            DeviceError: a config written by hand names a probe that is not available.
        """
        try:
            probe = self._probe_factory(config.devices.probe)
        except DeviceError as exc:
            if config.managed is None:
                raise
            self.mode_error = {"mode": config.managed.mode or "gpu",
                               "reason_code": "probe_failed",
                               "reason": f"{exc}; serving on the CPU instead"}
            return self._probe_factory("cpu")
        self.mode_error = None
        return probe

    @contextlib.asynccontextmanager
    async def using(self) -> AsyncIterator[ModelManager]:
        """One request: counted, so a swap waits for it, and held back while a swap runs."""
        while self._swapping:
            await asyncio.sleep(self.poll_seconds)
        self._in_flight += 1
        try:
            yield self._manager
        finally:
            self._in_flight -= 1

    def start(self) -> None:
        """Start the idle reaper (the app's startup)."""
        self._manager.start_reaper()

    async def reconfigure(self, config: AppConfig) -> None:
        """Serve ``config`` from now on: build its models, wait (up to
        :attr:`drain_timeout_seconds`) for the requests in flight, stop the old models, swap.

        Raises:
            DrainTimeout: requests were still in flight; the old config is still served.
            ConfigError: the new config cannot be served here; nothing changed.
        """
        async with self._lock:
            previous_error = self.mode_error
            try:
                manager = ModelManager(config, self._probe_for(config), self.settings,
                                       probe_factory=self._probe_factory)
            except Exception:
                self.mode_error = previous_error
                raise
            self._swapping = True
            try:
                deadline = time.monotonic() + self.drain_timeout_seconds
                while self._in_flight:
                    if time.monotonic() >= deadline:
                        self.mode_error = previous_error
                        raise DrainTimeout(f"{self._in_flight} request(s) still in flight after "
                                           f"{self.drain_timeout_seconds:.0f}s; nothing was "
                                           "changed")
                    await asyncio.sleep(self.poll_seconds)
                old, self._manager, self.config = self._manager, manager, config
                await old.shutdown("the server is switching to a new setup")
                manager.start_reaper()
            finally:
                self._swapping = False

    async def shutdown(self) -> None:
        """Stop every model (the app's shutdown)."""
        await self._manager.shutdown()
