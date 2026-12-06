"""How a model is served: the :class:`Engine` interface the gateway talks to.

An engine owns ONE model: it starts it on a device when asked, forwards requests to it, and
stops it when told. Almost every backend is "a server process on a loopback port", which
:class:`~omnia_infer.engines.process.ProcessEngine` implements once.

Add a backend: subclass ProcessEngine (or Engine, for something that is not a process),
declare an ``Options`` dataclass, and decorate the class with ``@register_engine("name")``.
"""

from __future__ import annotations

import abc
from typing import Any, ClassVar, Iterable, Optional

import httpx

from omnia_infer.config import ConfigError, ModelSpec, PathsConfig
from omnia_infer.devices import CpuLoad, Device, DeviceProbe
from omnia_infer.engines.options import EngineOptions, NoOptions


class EngineBusy(RuntimeError):
    """No device has room right now. A thing to wait out (503), not a bug to report."""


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
        options = EngineOptions(cls.Options)
        if spec.when_cpu_busy is not None:
            options.read(spec.profile(cpu_busy=True), f"{where} when_cpu_busy")
        return options.read(spec, where)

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

    @classmethod
    def computes_on_gpu(cls, backend: str) -> bool:
        """Whether a model placed by the ``backend`` probe computes on a GPU: on any but the
        CPU's, unless the engine has no build for that GPU (see faster-whisper)."""
        return backend != "cpu"

    @property
    def on_gpu(self) -> bool:
        """Whether this model computes on a GPU: what ``POST /stop {"device": "gpu"}`` stops,
        and what the GPU's idle timeout applies to."""
        return self.computes_on_gpu(type(self.probe).registry_name)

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

    def clarified(self, status: int, body: bytes) -> bytes:
        """A reply's body as the client is to see it: an error this engine's server words for
        itself, said plainly (see llama.cpp's). Anything else, unchanged."""
        return body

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
