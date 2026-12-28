"""What an engine is: one way of running models of one kind — the domain, never a running process.

    Batching          how one replica serves requests at once: ``none``, fixed ``slots``, or
                      ``continuous`` batching (§6.5)
    Engine            the ABC: ``builds`` per platform and mode, ``launch()``, ``support()``,
                      ``batching`` and ``sequence_limit()``, ``gauges`` (where one replica
                      publishes its load, §6.5)
    WorkerEngine      an engine served by a worker of ours, in its ``worker/`` folder: its launch
                      is written here once
    EngineSupport     per mode: supported | viable | reason_code
    ENGINES, register_engine
                      name -> Engine subclass, one registry for every kind

A kind's own base, with its paths, is ``<kind>/base.py``.

Stateless: what actually runs is a node agent's (``EngineProcess``), started from what
:meth:`Engine.launch` returns. That keeps the engines free of any dependency on serving (§3.2): an
``Engine`` only ever describes what to run, on what this machine allows, never how a child
process is supervised.

Add an engine: subclass the kind base, declare ``Options`` and ``builds``, implement
:meth:`Engine.launch`, decorate with ``@register_engine("name")``, in ``engine.py`` of a folder
``engines/<kind>/backends/<name>/`` (``registry.py`` finds it there); plus its locks beside it,
and catalog entries. No switch statement anywhere knows engine names (§2.3).
"""

from __future__ import annotations

import abc
import dataclasses
import enum
import math
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Mapping, TypeVar

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.contracts.engine.gauges import EngineGauges
from omnia_infer.core.registry import Registry
from omnia_infer.engines.builds.requirements import InstallPlan
from omnia_infer.engines.option_reader import EngineOptions, NoOptions

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.core.contracts.engine.launch import WorkerLaunch
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.engines.builds.platforms import PlatformBuild
    from omnia_infer.engines.launch import EngineEnv, ServedModel


@dataclasses.dataclass(frozen=True)
class EngineSupport:
    #: A build exists for this platform/mode, and its ``needs`` are satisfied (or waived).
    supported: bool
    #: False: supported, but not worth offering (too slow, §2.4's ``viable=False``).
    viable: bool = True
    #: A short, stable code ("no_build", "glibc_too_old", "cuda_driver_too_old", "not_viable");
    #: "" when supported and viable.
    reason_code: str = ""
    #: The learner-facing sentence for ``reason_code``; "" when supported and viable.
    reason: str = ""


class Batching(str, enum.Enum):
    """How one replica of an engine serves requests at once (§6.5, D5)."""

    #: One request at a time.
    NONE = "none"
    #: A fixed number of slots, one request to a slot.
    SLOTS = "slots"
    #: Continuous batching up to a sequence limit.
    CONTINUOUS = "continuous"


class Engine(abc.ABC):
    """One way of running models of one kind: what it runs on, what it installs, how it starts."""

    #: Its name (``@register_engine`` sets it); persisted in ``installed.json``.
    registry_name: ClassVar[str] = ""
    kind: ClassVar[Kind]
    #: Diagnostics-only label, as its makers write its name; never shown to the learner (D6).
    label: ClassVar[str] = ""
    Options: ClassVar[type] = NoOptions
    #: How one replica serves requests at once (§6.5): none, fixed slots, or continuous batching.
    batching: ClassVar[Batching] = Batching.NONE
    #: Where one replica publishes its load (§6.5); the agent scrapes it (D12). None by default.
    gauges: ClassVar[EngineGauges] = EngineGauges()
    #: Whether a request's length counts: its models have a window an operator may size.
    has_context: ClassVar[bool] = False
    #: Whether its server keeps a connection it says it keeps: else each request gets its own.
    keeps_connections: ClassVar[bool] = True
    #: Per platform and mode: data, never an ``if os ==`` (§2.4).
    builds: ClassVar[tuple["PlatformBuild", ...]] = ()
    #: What it needs of the system itself, as modules that must import in its environment: tried
    #: once it is installed. Where that fails, a model's next engine runs it.
    must_import: ClassVar[tuple[str, ...]] = ()
    #: An older engine it was a part of -> the install plans (``LockSelector.fingerprint``) that
    #: hold it too: a machine with one of those has this engine, with nothing to prepare.
    was_part_of: ClassVar[Mapping[str, tuple[str, ...]]] = MappingProxyType({})

    def support(self, mode: Mode, env: "Environment") -> EngineSupport:
        """Generic, from :attr:`builds`: the first build matching ``(mode, env.platform)``."""
        build = self._build_for(mode, env)
        if build is None:
            return EngineSupport(supported=False, viable=False, reason_code="no_build",
                                 reason=f"no build of this for {env.platform.os}/"
                                        f"{env.platform.arch}/{env.platform.accelerator}")
        shortfall = build.shortfall(env)
        if shortfall:
            return EngineSupport(supported=False, viable=False, reason_code="unsupported_host",
                                 reason=shortfall)
        return EngineSupport(supported=True, viable=build.viable,
                             reason_code="" if build.viable else "not_viable",
                             reason="" if build.viable else "too slow here")

    def requirements(self, mode: Mode, env: "Environment") -> InstallPlan:
        """The matching build's install plan; empty when there is none for ``(mode, env)``."""
        build = self._build_for(mode, env)
        return build.plan(env) if build is not None else InstallPlan()

    def _build_for(self, mode: Mode, env: "Environment"):
        return next((b for b in self.builds if b.matches(mode, env.platform)), None)

    @abc.abstractmethod
    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
              port: int) -> "WorkerLaunch":
        """The argv/env that serves ``model`` on ``device``, inside the engine's own ``env``,
        listening on the loopback ``port`` the caller already picked for this replica."""

    def sequence_limit(self, model: "ServedModel") -> int:
        """Requests one replica of ``model`` takes at once, which the gateway admits: 1 for an
        engine that does not batch; else ``max(1, model.parallel)``."""
        if self.batching is Batching.NONE:
            return 1
        return max(1, model.parallel)

    def can_offload(self, model: "ServedModel") -> bool:
        """Whether part of ``model``'s weights may stay in system RAM, so it runs on a GPU a
        little too small for all of them (placement's bounded offload). False unless an engine
        says how (:meth:`offloaded`)."""
        return False

    def offloaded(self, model: "ServedModel", share: float) -> "ServedModel":
        """``model`` with ``share`` (0..1) of its weights kept in system RAM: its options say so,
        and its ``required_mib`` is what stays on the GPU. Only asked where
        :meth:`can_offload` said yes."""
        raise NotImplementedError(f"{self.registry_name} cannot keep weights in system RAM")

    @staticmethod
    def _with_offload(model: "ServedModel", share: float, **options: Any) -> "ServedModel":
        """``model``, ``options`` laid over its own, needing ``share`` less of its device."""
        return dataclasses.replace(model, options={**model.options, **options},
                                   required_mib=math.ceil(model.required_mib * (1.0 - share)))

    def context_tokens(self, model: "ServedModel") -> int:
        """The tokens one request to ``model`` may hold, prompt and output together, as this
        engine serves it; 0 for an engine with no such window, or one that does not say."""
        return 0

    def catalog_options(self, variant: Any, mode: Mode, weights_dir: "Path") -> dict[str, Any]:
        """What a catalog model's options have to say on this machine beside what the catalog
        says: for most engines, where its weights are (``FetchWeightsStep`` wrote
        ``weights_dir``). None for an engine that finds them by itself in ``EngineEnv``. An
        option the catalog fixed stays.

        ``variant`` (``.assets``, ``.options``) is read as it is, never imported by type:
        ``engines`` knows no catalog (§3.2)."""
        return {}

    @staticmethod
    def variant_folder(variant: Any, weights_dir: "Path") -> "Path":
        """The folder inside a model's own where ``variant``'s files lie (its ``[[weights]]`` row's
        ``folder``, read from its first asset), so that two variants' files never meet; the
        model's folder itself where they lie there, and for a variant with none."""
        assets = getattr(variant, "assets", ())
        return weights_dir / PurePosixPath(assets[0].path).parent if assets else weights_dir

    def publishes_kv_events(self, model: "ServedModel") -> bool:
        """Whether each replica of ``model``, as it is configured, tells what its prefix cache
        holds (its launch's ``kv_events``, D25): the router then sends a prompt where most of it
        is cached."""
        return False

    def check_options(self, model: "ServedModel") -> Any:
        """``model``'s options as this engine's ``Options``, or ``ConfigError`` naming the
        mistake."""
        return EngineOptions(self.Options).read(model, f"model {model.id!r} "
                                                       f"({self.registry_name})")


class WorkerEngine(Engine):
    """An engine served by a worker of ours: its command line, settings and environment.

    The class :attr:`worker` names, in the engine's ``worker/`` folder, is run by ``python -m
    omnia_infer.engines.worker`` inside the engine's environment. What to run is written here,
    once."""

    worker: ClassVar[str]
    #: Whether its package would fetch from the Hugging Face hub what it does not find: every
    #: model's files are here, so it is told not to.
    knows_the_hub: ClassVar[bool] = False

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> "WorkerLaunch":
        import json

        from omnia_infer.core.contracts.engine.launch import WorkerLaunch

        settings = self.worker_settings(model, device)
        argv = (str(env.python), "-m", "omnia_infer.engines.worker", self.worker_path(),
                "--model-id", model.id, "--model-dir", str(self.weights_dir(model, env)))
        if settings:
            argv += ("--settings", json.dumps(settings, sort_keys=True, separators=(",", ":")))
        return WorkerLaunch(argv=(*argv, "--host", "127.0.0.1", "--port", str(port)),
                            env=self.worker_env(model, env), library_dirs=env.library_dirs)

    @classmethod
    def worker_path(cls) -> str:
        """``<module>:<Class>`` of its worker's side: beside this engine's own module."""
        return f"{cls.__module__.rpartition('.')[0]}.worker:{cls.worker}"

    def weights_dir(self, model: "ServedModel", env: "EngineEnv") -> "Path | str":
        """Where a fetch put ``model``'s weights (``HomeLayout.model_dir``); for an engine that can
        fetch by itself, a repository's name as it was written."""
        return env.model_cache / self.kind.value / model.id

    def worker_settings(self, model: "ServedModel", device: "Device") -> dict[str, Any]:
        """What the worker is started with, by the names of its ``Settings``: this model's
        options, checked, where one is not at its default. An engine adds what nobody configures:
        the device it is given, a knob of this server.

        ``model``, a folder of this machine, is not among them: ``--model-dir`` says it (a launch
        that goes to another machine has its paths translated there, never inside JSON)."""
        options = self.check_options(model)
        return {f.name: getattr(options, f.name) for f in dataclasses.fields(options)
                if f.name != "model" and getattr(options, f.name) != f.default}

    def worker_env(self, model: "ServedModel", env: "EngineEnv") -> dict[str, str]:
        """Variables of its process, beside the server's own."""
        return env.hub(offline=True) if self.knows_the_hub else {}


T = TypeVar("T", bound=type)

#: One registry for every kind of engine — text, stt, tts, embeddings, image, ocr, vad alike.
ENGINES: Registry = Registry("engine")


def register_engine(name: str) -> Callable[[T], T]:
    return ENGINES.register(name)
