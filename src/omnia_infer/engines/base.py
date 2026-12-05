"""How a model is served: the :class:`Engine` interface, and :class:`ProcessEngine`.

An engine owns ONE model: it starts it on a device when asked, forwards requests to it, and
stops it when told. Almost every backend is "a server process on a loopback port", so
:class:`ProcessEngine` implements everything that is hard about that once — one start at a time,
a real readiness wait, ending the whole process tree, the idle clock — and a backend only says
which command to run (:meth:`ProcessEngine.command`) and what options it takes (``Options``).

Add a backend: subclass ProcessEngine (or Engine, for something that is not a process),
declare an ``Options`` dataclass, and decorate the class with ``@register_engine("name")``.
"""

from __future__ import annotations

import abc
import asyncio
import contextlib
import dataclasses
import json
import os
import socket
import sys
import time
import typing
from typing import Any, ClassVar, Iterable, Optional

import httpx

from omnia_infer.config import ConfigError, ModelSpec, PathsConfig
from omnia_infer.devices import CpuLoad, Device, DeviceProbe
from omnia_infer.engines.diagnostics import FailureOutput
from omnia_infer.engines.processes import ProcessTree


class EngineBusy(RuntimeError):
    """No device has room right now. A thing to wait out (503), not a bug to report."""


def _say(message: str) -> None:
    """Print one lifecycle line, and never raise.

    Closing the terminal the gateway runs in is the SIGHUP that starts its shutdown, and from
    then on stdout is a hung-up tty where a print is an OSError. Raised inside a stop, it would
    leave that model's processes, and every model stopped after it, running.
    """
    with contextlib.suppress(OSError):
        print(message, flush=True)


def prepend_library_path(env: dict[str, str], folders: Iterable[str]) -> dict[str, str]:
    """``env`` with ``folders`` first where this OS looks for shared libraries: ``PATH`` on
    Windows (DLLs), ``DYLD_LIBRARY_PATH`` on macOS, ``LD_LIBRARY_PATH`` elsewhere."""
    folders = [str(f) for f in folders if f]
    if not folders:
        return env
    name = ("PATH" if sys.platform == "win32" else
            "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
    existing = env.get(name, "")
    env[name] = os.pathsep.join([*folders, *([existing] if existing else [])])
    return env


@dataclasses.dataclass(frozen=True)
class NoOptions:
    """For an engine that takes none."""


#: What an option of each type takes, in the words an error uses.
_WANTED = {bool: "true or false", int: "a whole number", float: "a number", str: "a string"}


def _fits(hint: Any, value: Any) -> bool:
    """Whether a value, as TOML gives it, is a ``hint``: a bool is no number here, whatever
    Python's subclassing says, and a whole number is a fine float."""
    if isinstance(value, bool):
        return hint is bool
    return isinstance(value, (int, float) if hint is float else hint)


def _option(where: str, name: str, hint: Any, value: Any) -> Any:
    """``value`` as the option ``name``, of type ``hint``, takes it.

    A list becomes a tuple where the option is one, and a whole number a float. Nothing else is
    converted: a string where a list belongs is refused, not split into characters.

    Raises:
        ConfigError: naming the option and what it takes.
    """
    if typing.get_origin(hint) is tuple:
        item = typing.get_args(hint)[0]
        if isinstance(value, (list, tuple)) and all(_fits(item, v) for v in value):
            return tuple(value)
        wanted = f"a list, each item {_WANTED[item]}"
    elif hint in _WANTED:
        if _fits(hint, value):
            return float(value) if hint is float else value
        wanted = _WANTED[hint]
    else:
        return value  # a type with no rule here is the engine's own business
    raise ConfigError(f"{where}: option {name!r} must be {wanted}, not {value!r}")


class Engine(abc.ABC):
    """One served model. The gateway talks only to this interface."""

    #: The engine's settings, filled from the model's ``[models.options]`` table.
    Options: ClassVar[type] = NoOptions
    #: The device backends (probe names) this engine can run on.
    backends: ClassVar[tuple[str, ...]] = ()
    registry_name: ClassVar[str] = ""

    def __init__(self, spec: ModelSpec, probe: DeviceProbe, paths: PathsConfig) -> None:
        self.check_platform(spec, type(probe).registry_name)
        self.spec = spec
        self.probe = probe
        self.paths = paths
        #: The options of the run it is in: a start on a busy CPU takes ``when_cpu_busy``'s.
        self.options = self.check_options(spec)

    @classmethod
    def check_platform(cls, spec: ModelSpec, backend: str) -> None:
        """Refuse ``spec`` on a machine whose devices are ``backend``, if this engine does not
        run there. Public, like :meth:`check_options`, so ``omnia-infer models`` refuses it too."""
        if backend not in cls.backends:
            raise ConfigError(
                f"model {spec.id!r}: engine {spec.engine!r} runs on "
                f"{', '.join(cls.backends) or 'nothing'}, but this machine's devices are "
                f"{backend!r} — pick another engine, or set [devices] probe"
            )

    @classmethod
    def check_options(cls, spec: ModelSpec) -> Any:
        """``spec``'s options as this engine's ``Options``, or ConfigError naming the mistake.

        Public so that ``omnia-infer models`` checks a config exactly as ``serve`` will: a mistake
        that passes the one and fails the other is a service in a restart loop. The
        ``when_cpu_busy`` options are checked too, now rather than at the first start on a busy
        CPU, hours later.
        """
        where = f"model {spec.id!r} ({spec.engine})"
        if spec.when_cpu_busy is not None:
            cls._options(spec.profile(cpu_busy=True), f"{where} when_cpu_busy")
        return cls._options(spec, where)

    @classmethod
    def _options(cls, spec: ModelSpec, where: str) -> Any:
        hints = typing.get_type_hints(cls.Options)
        known = {f.name: hints[f.name] for f in dataclasses.fields(cls.Options)}
        unknown = set(spec.options) - set(known)
        if unknown:
            raise ConfigError(
                f"{where}: unknown option(s) {', '.join(sorted(unknown))}; "
                f"known: {', '.join(sorted(known)) or 'none'}"
            )
        values = {name: _option(where, name, known[name], value)
                  for name, value in spec.options.items()}
        try:
            return cls.Options(**values)
        except (TypeError, ValueError) as exc:  # a required option missing; a bad combination
            raise ConfigError(f"{where}: {exc}") from None

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def kind(self) -> str:
        return self.spec.kind

    @property
    @abc.abstractmethod
    def running(self) -> bool: ...

    @property
    @abc.abstractmethod
    def device(self) -> Optional[Device]: ...

    @property
    def required_mib(self) -> int:
        """Device memory the model declared for the run it is in: its spec's, or its
        ``when_cpu_busy`` profile's when it started with that."""
        return self.device_need(self.spec)

    def device_need(self, profile: ModelSpec) -> int:
        """The device memory ``profile`` takes on this machine's devices: what it declares,
        unless the engine runs on the CPU here (then 0: the device only holds its place)."""
        return profile.required_mib

    def computes_on_device(self) -> bool:
        """Whether it computes on the device it is placed on; False where it runs on the CPU
        beside a GPU it cannot use, and so needs neither its memory nor that it be free."""
        return True

    @abc.abstractmethod
    async def ensure_running(self, prefer: Iterable[str] = (), *, single_device: bool = False,
                             cpu: Optional[CpuLoad] = None) -> None:
        """Start the model if it is not up; ``prefer`` = device ids other models already hold.

        With ``single_device``, only a device in ``prefer`` will do, when it names one. ``cpu``
        is the host's load as the start was decided: busy, the model starts with its
        ``when_cpu_busy`` profile.

        Raises:
            EngineBusy: when no device has room.
        """

    @abc.abstractmethod
    async def forward(self, method: str, path: str, body: bytes, headers: dict,
                      prefer: Iterable[str] = (), *, single_device: bool = False,
                      cpu: Optional[CpuLoad] = None) -> httpx.Response:
        """Send one request. A streamed reply (``text/event-stream``) comes back with its body
        not read yet: the caller passes it on as it arrives, then closes it and calls
        :meth:`touch`. Any other reply comes back read and closed."""

    @abc.abstractmethod
    def touch(self) -> None:
        """A streamed reply has just ended: the model was in use until now."""

    @abc.abstractmethod
    async def stop(self, reason: str) -> None: ...

    @abc.abstractmethod
    def idle_seconds(self) -> float:
        """Seconds since the last request finished (0 when never used)."""

    @abc.abstractmethod
    def status(self) -> dict: ...


class ProcessEngine(Engine):
    """A model served by a child process on a loopback port."""

    #: GET here answers 200 once the process can take requests.
    health_path: ClassVar[str] = "/health"
    startup_timeout_seconds: ClassVar[float] = 900.0
    #: How often a start asks whether the process answers yet.
    startup_poll_seconds: ClassVar[float] = 2.0
    shutdown_grace_seconds: ClassVar[float] = 20.0
    #: How long SIGKILLed processes get to vanish. They cannot refuse it, so this only covers
    #: dying, and it is reached only by one wedged in a driver.
    kill_wait_seconds: ClassVar[float] = 5.0
    #: How this operating system holds a model's processes as one (see engines/processes).
    process_tree: ClassVar[type[ProcessTree]] = ProcessTree.for_platform()

    def __init__(self, spec: ModelSpec, probe: DeviceProbe, paths: PathsConfig, *,
                 python: str = sys.executable) -> None:
        super().__init__(spec, probe, paths)
        self.python = python
        self._group: Optional[ProcessTree] = None
        self._device: Optional[Device] = None
        #: The model as its last start ran it: the spec, or with ``when_cpu_busy`` laid over it.
        self._profile = spec
        self._lock = asyncio.Lock()
        #: The task ending the last run, while it does: a /stop and the shutdown do not take the
        #: lock, and whoever started it may be cancelled before it is done.
        self._stopping: Optional[asyncio.Task] = None
        self._last_used = 0.0
        self._started_at = 0.0
        self._starting = False
        #: Where this run's lines start in its log: what a failed start reports is its own.
        self._log_offset = 0
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))

    # --- what a backend declares -------------------------------------------------------------
    @abc.abstractmethod
    def command(self, device: Device) -> list[str]:
        """The argv that serves this model on ``self.spec.port``."""

    def environment(self, device: Device) -> dict[str, str]:
        """The child's environment: pinned to ``device``, downloads kept in the model cache.

        The hub cache moves, HF_HOME does not: that is also where ``huggingface-cli login``
        keeps its token, and without the token a gated model is a 401.
        """
        env = dict(os.environ)
        env.update(dict(device.env))
        env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        env["HF_HUB_CACHE"] = str(self.paths.hf_hub_cache)
        return env

    @property
    def upstream_model(self) -> str:
        """The name the engine serves its model under, given to every request it is sent.

        The model's id, which is vLLM's ``--served-model-name`` and llama.cpp's ``--alias``.
        Always rewritten, because the manager hands an unknown id to the first model of its
        kind: a client still using an old id then reaches the engine under a name it knows,
        instead of getting its 404.
        """
        return self.spec.id

    def titled(self, title: str, module: str, *args: str) -> list[str]:
        """Run ``module``'s ``main()`` under a neutral process title (see workers/titled.py)."""
        return [self.python, "-m", "omnia_infer.workers.titled", title, module, *args]

    # --- state -------------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._group is not None and self._group.poll() is None

    @property
    def device(self) -> Optional[Device]:
        return self._device if self.running else None

    @property
    def required_mib(self) -> int:
        return self.device_need(self._profile)

    @property
    def profile(self) -> str:
        """The settings the last start ran with: ``when_cpu_busy`` or ``default``."""
        return "default" if self._profile is self.spec else "when_cpu_busy"

    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_used if self._last_used else 0.0

    def status(self) -> dict:
        return {
            "kind": self.kind,
            "engine": self.registry_name,
            "running": self.running,
            "starting": self._starting,
            "device": self._device.id if self.running and self._device else None,
            "profile": self.profile if self.running else None,
            "idle_seconds": round(self.idle_seconds(), 1),
            "uptime_seconds": round(time.monotonic() - self._started_at, 1) if self.running else 0.0,
        }

    # --- lifecycle ---------------------------------------------------------------------------
    async def ensure_running(self, prefer: Iterable[str] = (), *, single_device: bool = False,
                             cpu: Optional[CpuLoad] = None) -> None:
        """Start the model if it is not up. Safe to call from every request.

        Holds the lock across the whole cold start, readiness wait included: a second request
        arriving mid-start must queue behind it, not conclude the model is down and launch a
        second copy onto the same device.
        """
        async with self._lock:
            if self.running:
                return
            if self._stopping is not None:
                # A /stop is still ending the last run, whose processes hold the port and the
                # device until they are gone: started now, this would fail on the port.
                await asyncio.shield(self._stopping)
            if self._group is not None:
                # It exited on its own (a crash, the OOM killer), and what it left behind was
                # killed when that was found. The stop waits for that to be gone: until then it
                # holds the port, and memory the device pick below would count as taken.
                await self.stop("exited")
            profile = self.spec.profile(cpu_busy=cpu is not None and cpu.busy)
            prefer = tuple(prefer)
            need = self.device_need(profile)
            device = self.probe.pick(need, prefer, single_device=single_device,
                                     computes=self.computes_on_device())
            if device is None:
                where = (f"{prefer[0]}, the device the other models are on, does not have"
                         if single_device and prefer else "no device has")
                raise EngineBusy(f"{where} {need} MiB free right now "
                                 f"for {self.id!r} — nothing was started")
            self._profile, self.options = profile, self.check_options(profile)
            _say(f"[{self.id}] starting on {device.id} with its {self.profile} settings "
                 f"({need} MiB): {cpu or 'CPU load unknown'}")
            self._starting = True
            try:
                await self._wait_until_ready(self._launch(device))
            except BaseException:
                # A start that did not finish holds no device — the invariant lives here, at the
                # only place that owns the lifecycle, so no future failure mode can forget it.
                await self.stop("startup failed")
                raise
            finally:
                self._starting = False

    def _launch(self, device: Device) -> ProcessTree:
        self._check_port_is_free()
        self.paths.logs.mkdir(parents=True, exist_ok=True)
        self.paths.hf_hub_cache.mkdir(parents=True, exist_ok=True)
        # The child gets its own copy of the log's descriptor. The parent's is closed here rather
        # than left to the garbage collector.
        with open(self.paths.logs / f"{self.id}.log", "ab", buffering=0) as log:
            log.write(f"\n=== {self.id} on {device.id} at {time.strftime('%F %T')} ===\n".encode())
            self._log_offset = log.tell()
            # A tree of its own, so stopping it takes the worker children too.
            group = self.process_tree.launch(self.command(device), env=self.environment(device),
                                             stdout=log, stderr=log)
        self._group, self._device = group, device
        self._started_at = self._last_used = time.monotonic()
        return group

    def _port_is_free(self) -> bool:
        """Whether nothing listens on this engine's port.

        Bound with SO_REUSEADDR, as the engines' own servers bind: a connection from the last
        run still in TIME_WAIT is not a listener. Not on Windows: there SO_REUSEADDR binds over a
        live listener, so every port would look free, and a plain bind already ignores TIME_WAIT.
        """
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", self.spec.port))
            except OSError:
                return False
        return True

    def _check_port_is_free(self) -> None:
        """Refuse a port something already listens on.

        Most likely an engine left behind by a gateway that died: it would answer the new
        start's health check, then take its traffic, from a device nobody accounts for.

        No defence against other users of this machine. The engines' ports take no token, so
        anyone here can reach a model directly, or bind its port between this check and the
        engine's own bind; and on macOS, a listener on 0.0.0.0 passes the check.
        """
        if not self._port_is_free():
            raise RuntimeError(f"port {self.spec.port} is in use (a leftover engine?); "
                               f"nothing was started for {self.id!r}")

    async def _port_released(self, within: float) -> None:
        """Wait, up to ``within`` seconds, for this engine's port to come free.

        After a stop, the only listener there was the engine's own, and macOS frees a dead
        listener's port up to a millisecond after its process is gone: a start straight after
        would still find it taken, and blame a leftover.
        """
        deadline = time.monotonic() + within
        while not self._port_is_free() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

    async def _wait_until_ready(self, group: ProcessTree) -> None:
        """Poll until ``group`` answers its health check.

        Asked of the group THIS start launched, not of whatever ``_group`` holds now: a /stop
        does not wait for the lock a start holds, and a start that only checked ``_group``
        would go on polling a dead port for the whole startup timeout.
        """
        deadline = time.monotonic() + self.startup_timeout_seconds
        url = f"http://127.0.0.1:{self.spec.port}{self.health_path}"
        while time.monotonic() < deadline:
            ready = False
            with contextlib.suppress(Exception):  # not up yet is the normal case here
                ready = (await self._client.get(url, timeout=5.0)).status_code == 200
            # After the health check, which a stop may have happened during.
            if self._group is not group:
                raise RuntimeError(f"{self.id!r} was stopped while starting")
            code = group.poll()
            if code is not None:
                raise RuntimeError(self._exit_message(code))
            if ready:
                return
            await asyncio.sleep(self.startup_poll_seconds)
        raise RuntimeError(f"{self.id!r} did not become ready within "
                           f"{self.startup_timeout_seconds:.0f}s")

    def _exit_message(self, code: int) -> str:
        """Why a start ended: its exit code, and the last lines of its log that say why (a
        library the loader could not find, say), masked. The log is named relatively on
        purpose: this reaches every token holder in a 502, and the full path would tell them the
        server's user name."""
        said = FailureOutput.from_log(self.paths.logs / f"{self.id}.log",
                                      self._log_offset).summary()
        why = f": {said}" if said else ""
        return (f"{self.id!r} exited with code {code} during startup{why}; see "
                f"logs/{self.id}.log in the server's state folder")

    async def stop(self, reason: str) -> None:
        """End the process TREE, and return once nothing of it is left.

        The ending runs as a task of its own, which every later stop and start waits for:
        whoever asked for it may be cancelled before it is done (a shutdown cancels the reaper
        mid-stop), and the group must end all the same. A stop that finds the group already
        taken waits for the same task, so a shutdown arriving during a /stop does not leave
        before the old engine is gone.
        """
        group, self._group = self._group, None
        device, self._device = self._device, None
        if group is not None:
            self._stopping = asyncio.ensure_future(self._end(group, device, reason))
        if self._stopping is not None:
            # Shielded: a caller cancelled here leaves the ending running.
            await asyncio.shield(self._stopping)

    async def _end(self, group: ProcessTree, device: Optional[Device], reason: str) -> None:
        """Ask the tree to stop, kill it once the grace period is up, and wait until it is gone.

        The tree, not only the leader: a worker left running keeps the device's memory, which
        would defeat the idle timer. A tree already over (see :class:`PosixProcessGroup`) gets
        no signal at all. Killed first, logged after (see :func:`_say`).
        """
        try:
            group.terminate()
            _say(f"[{self.id}] stopping ({device.id if device else '?'}): {reason}")
            if not await group.exited(within=self.shutdown_grace_seconds):
                group.kill()
                # A kill cannot be refused: this only waits for the leader to go, and reaps it.
                await group.exited(within=self.kill_wait_seconds)
            # What was killed with or after the leader may still be dying, holding the port and
            # the device's memory.
            await group.gone(within=self.kill_wait_seconds)
            await self._port_released(within=1.0)
        except asyncio.CancelledError:
            # The shield keeps a cancelled CALLER from ending this; only the interpreter's
            # teardown after a forced quit cancels the task itself. No grace is left to give, so
            # end the tree now rather than leave a model holding its device. kill() checks
            # the leader first, so a POSIX group already over is never signalled.
            group.kill()
            raise
        finally:
            if self._stopping is asyncio.current_task():
                self._stopping = None

    # --- traffic -----------------------------------------------------------------------------
    def rewrite(self, body: bytes) -> bytes:
        """Set the request's ``model`` to :attr:`upstream_model`; anything but a JSON object is
        forwarded untouched."""
        target = self.upstream_model
        # A JSON object starts with "{": anything else (a multipart recording of 120 MB, say)
        # is passed on without being decoded first.
        if not target or body[:256].lstrip()[:1] != b"{":
            return body
        try:
            payload = json.loads(body)
        except ValueError:
            return body
        if not isinstance(payload, dict):
            return body
        payload["model"] = target
        return json.dumps(payload).encode()

    async def forward(self, method: str, path: str, body: bytes, headers: dict,
                      prefer: Iterable[str] = (), *, single_device: bool = False,
                      cpu: Optional[CpuLoad] = None) -> httpx.Response:
        """Send one request, starting the model first if needed (see :meth:`ensure_running`).

        The idle clock is reset on the way in AND out: only in would let the timer fire during a
        long generation; only out would let a stalled request look idle.
        """
        await self.ensure_running(prefer, single_device=single_device, cpu=cpu)
        self._last_used = time.monotonic()
        try:
            request = self._client.build_request(
                method, f"http://127.0.0.1:{self.spec.port}{path}", content=self.rewrite(body),
                headers=headers)
            response = await self._client.send(request, stream=True)
            if "text/event-stream" in response.headers.get("content-type", ""):
                return response  # passed on as it arrives (see Engine.forward)
            try:
                await response.aread()
            finally:
                await response.aclose()
            return response
        finally:
            self._last_used = time.monotonic()

    def touch(self) -> None:
        self._last_used = time.monotonic()

    async def stop_if_idle(self, timeout_seconds: float) -> bool:
        """Stop when idle for ``timeout_seconds`` — re-checked under the lock, so a request that
        arrived meanwhile is never killed mid-generation."""
        if not self.running or not self._last_used or self.idle_seconds() < timeout_seconds:
            return False
        async with self._lock:
            if self.running and self.idle_seconds() >= timeout_seconds:
                await self.stop(f"idle for {self.idle_seconds() / 60:.1f} min")
                return True
        return False
