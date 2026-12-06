"""The models this gateway serves: building their engines, routing to them, sharing devices.

Each model is placed by the probe its ``[[models]]`` entry names, or the config's ``[devices]``
probe: a managed home runs a model chosen in CPU mode on the CPU's while its others run on the
GPU's, and the two kinds of device are handed back (``/stop``) and timed out apart.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
from typing import Callable, Iterable, Optional

from omnia_infer.config import AppConfig, ModelSpec
from omnia_infer.devices import CpuLoad, DeviceProbe, detect
from omnia_infer.engines import ENGINES, Engine
from omnia_infer.server.serving.placement import Placement
from omnia_infer.server.settings import RuntimeSettings


class ModelNotServed(LookupError):
    """A request named a model this server does not serve as a model of its kind."""

    def __init__(self, kind: str, requested: str, served: list[str]) -> None:
        self.kind = kind
        self.requested = requested
        self.served = list(served)
        super().__init__(
            f"this server does not serve {requested!r} as a {kind} model; it serves "
            f"{', '.join(repr(s) for s in self.served)}. Ask for one of those, or an admin can "
            f"set {requested!r} up (PUT /setup, or omnia-infer init)")


class ModelManager:
    """One engine per configured model, and the rules for which one answers a request."""

    def __init__(self, config: AppConfig, probe: DeviceProbe,
                 settings: Optional[RuntimeSettings] = None, *,
                 cpu_load: Optional[Callable[[], Optional[CpuLoad]]] = None,
                 probe_factory: Optional[Callable[[str], DeviceProbe]] = None) -> None:
        """``probe`` places every model that names none of its own (``[devices] probe``);
        ``probe_factory`` builds the probe a model names (``[[models]] probe``), once each."""
        import omnia_infer.platforms  # noqa: F401 - registers the platform-only engines

        self.config = config
        self.probe = probe
        self._probe_factory = probe_factory or detect
        #: Every probe in use by name, the config's own first.
        self.probes: dict[str, DeviceProbe] = {type(probe).registry_name: probe}
        # Where placement asks for a device: the config says whether this machine is shared.
        probe.exclusive = config.devices.exclusive
        self.settings = settings or RuntimeSettings.from_config(config)
        self.engines: dict[str, Engine] = {
            spec.id: ENGINES.get(spec.engine)(spec, self._probe_of(spec), config.paths)
            for spec in config.models
        }
        self.placement = Placement(
            self.engines, single_device=config.devices.single_device,
            cpu_load=cpu_load or functools.partial(CpuLoad.read, config.server.cpu_busy_load))
        self._warming: dict[str, asyncio.Task] = {}
        #: Why the last warm-up of a model failed, until one succeeds.
        self.warm_failures: dict[str, str] = {}
        self._reaper: Optional[asyncio.Task] = None

    def _probe_of(self, spec: ModelSpec) -> DeviceProbe:
        """The probe that places ``spec``: the one it names, or the config's.

        Raises:
            DeviceError: the probe it names is not available here.
        """
        name = spec.probe
        if not name or name == type(self.probe).registry_name:
            return self.probe
        if name not in self.probes:
            probe = self._probe_factory(name)
            probe.exclusive = self.config.devices.exclusive
            self.probes[name] = probe
        return self.probes[name]

    # --- routing -----------------------------------------------------------------------------
    def route(self, kind: str, requested: str = "") -> Optional[Engine]:
        """The engine for ``kind`` that serves ``requested``; the first of that kind when the
        request names no model.

        Strict on purpose: a request that names a model is answered by that model or refused.
        Answered by another, the client shows the reply as the model it picked (a learner who
        chose whisper-small.en got whisper-large-v3-turbo's transcript, and nothing said so).

        Returns:
            None when no model of ``kind`` is set up here.

        Raises:
            ModelNotServed: ``requested`` is not a model of ``kind`` this server serves.
        """
        engines = [e for e in self.engines.values() if e.kind == kind]
        if not engines:
            return None
        if not requested:
            return engines[0]
        engine = next((e for e in engines if e.id == requested), None)
        if engine is None:
            raise ModelNotServed(kind, requested, [e.id for e in engines])
        return engine

    def listing(self) -> list[dict]:
        """``GET /v1/models``: from config, without starting anything."""
        return [{"id": e.id, "object": "model", "owned_by": "omnia-infer", "kind": e.kind}
                for e in self.engines.values()]

    # --- lifecycle ---------------------------------------------------------------------------
    async def forward(self, engine: Engine, method: str, path: str, body: bytes, headers: dict):
        async with self.placement.admitted(engine) as start:
            return await engine.forward(method, path, body, headers, start.prefer,
                                        single_device=start.single_device, cpu=start.cpu)

    def warm(self, kinds: Iterable[str]) -> list[str]:
        """Start every model of ``kinds`` in the background; returns what is warming."""
        for engine in self.engines.values():
            if engine.kind in kinds and not engine.running and engine.id not in self._warming:
                self._warming[engine.id] = asyncio.create_task(self._warm_one(engine))
        return sorted(self._warming)

    async def _warm_one(self, engine: Engine) -> None:
        try:
            await self.placement.start(engine)
            self.warm_failures.pop(engine.id, None)
        except Exception as exc:  # noqa: BLE001 - reported in /status, never raised into the loop
            self.warm_failures[engine.id] = str(exc) or type(exc).__name__
            print(f"[{engine.id}] warm-up failed: {exc}", flush=True)
        finally:
            self._warming.pop(engine.id, None)

    def status(self) -> dict:
        out = {}
        for engine_id, engine in self.engines.items():
            state = engine.status()
            state["starting"] = bool(state.get("starting")) or engine_id in self._warming
            state["in_flight"] = self.placement.in_flight(engine)
            state["on_gpu"] = engine.on_gpu
            out[engine_id] = state
        return out

    def on_gpu(self) -> dict[str, bool]:
        """Each model's id, and whether it computes on a GPU."""
        return {engine_id: engine.on_gpu for engine_id, engine in self.engines.items()}

    async def stop_all(self, reason: str, *, device: Optional[str] = None) -> list[str]:
        """Stop every engine at once, so a shutdown takes as long as the slowest stop rather than
        the sum of them all, and one that fails does not leave the others running.

        Args:
            device: ``gpu`` stops only the models that compute on a GPU, ``cpu`` only the
                others; None stops every one.

        Returns:
            The ids of the models that were running, and were stopped.
        """
        engines = [e for e in self.engines.values() if self._on(e, device)]
        running = [e.id for e in engines if e.running]
        results = await asyncio.gather(*(e.stop(reason) for e in engines), return_exceptions=True)
        for engine, result in zip(engines, results, strict=True):
            if isinstance(result, BaseException):
                print(f"[{engine.id}] stop failed: {result!r}", flush=True)
        return running

    @staticmethod
    def _on(engine: Engine, device: Optional[str]) -> bool:
        """Whether ``engine`` is on ``device`` (``gpu`` or ``cpu``); every engine is on None."""
        return device is None or engine.on_gpu == (device == "gpu")

    def start_reaper(self) -> None:
        self._reaper = asyncio.create_task(self._reap_forever())

    async def _reap_forever(self) -> None:
        while True:
            await asyncio.sleep(self.config.server.reaper_interval_seconds)
            for engine in self.engines.values():
                stop_if_idle = getattr(engine, "stop_if_idle", None)
                if stop_if_idle is not None:
                    # Read on every tick: a client may change it while the gateway runs.
                    await stop_if_idle(self.settings.idle_timeout_seconds_on(
                        "gpu" if engine.on_gpu else "cpu"))

    async def shutdown(self, reason: str = "gateway shutting down") -> None:
        """Stop the reaper, any warm-up, and every model (``reason`` goes to the log)."""
        if self._reaper is not None:
            self._reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper
        # A warm-up still starting could otherwise finish its launch after stop_all has looked,
        # and leave an engine holding its device once the gateway is gone. A start cancelled
        # part-way stops what it launched (Engine.ensure_running).
        warming = list(self._warming.values())
        for task in warming:
            task.cancel()
        await asyncio.gather(*warming, return_exceptions=True)
        await self.stop_all(reason)
