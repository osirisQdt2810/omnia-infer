"""``Engine``: one way of running models of one kind — the domain, never a running process.

Stateless: the thing that actually runs is a :class:`~omnia_infer.serving.worker.Worker`,
constructed by the serving layer from what :meth:`Engine.launch` returns. That keeps ``engines``
free of any dependency on ``serving`` (§3.2): an ``Engine`` only ever describes what to run, on
what this machine allows, never how a child process is supervised.

Add an engine: subclass the kind base (``text.TextEngine`` etc.), declare ``Options`` and
``builds``, implement :meth:`launch`, and decorate with ``@register_engine("name")``.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, ClassVar

from omnia_infer_client.schemas.common import Kind, Mode

from omnia_infer.engines.engine_support import EngineSupport
from omnia_infer.engines.options import EngineOptions, NoOptions
from omnia_infer.engines.requirements import InstallPlan

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.config.sections.served_model import ServedModel
    from omnia_infer.devices import Device
    from omnia_infer.devices.machine import Environment
    from omnia_infer.engines.platform_build import PlatformBuild
    from omnia_infer.engines.worker_launch import WorkerLaunch
    from omnia_infer.install.env.engine_env import EngineEnv


class Engine(abc.ABC):
    """One way of running models of one kind."""

    #: The registry name (``@register_engine`` sets it); persisted in ``installed.json``.
    name: ClassVar[str] = ""
    kind: ClassVar[Kind]
    #: Diagnostics-only label ("faster-whisper"); never shown to the learner (D6).
    label: ClassVar[str] = ""
    Options: ClassVar[type] = NoOptions
    #: Requests one replica takes at once, unless a model overrides it.
    max_concurrency: ClassVar[int] = 1
    #: Per platform and mode: data, never an ``if os ==`` (§2.4).
    builds: ClassVar[tuple["PlatformBuild", ...]] = ()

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
                                 reason=shortfall, backend=self.name)
        return EngineSupport(supported=True, viable=build.viable,
                             reason_code="" if build.viable else "not_viable",
                             reason="" if build.viable else "too slow here", backend=self.name)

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

    def device_need(self, model: "ServedModel", mode: Mode) -> int:
        """Device memory ``model`` takes in ``mode``: what it declares, unless this engine
        computes on the CPU in that mode (then 0: the device only holds its place)."""
        return model.required_mib if self.computes_on_gpu_in(mode) else 0

    def computes_on_gpu_in(self, mode: Mode) -> bool:
        """Whether a model in ``mode`` computes on a GPU with this engine; False for an engine
        that has no GPU build at all (faster-whisper's GPU mode is the exception elsewhere)."""
        return mode == Mode.GPU

    def adapt_error(self, status: int, body: bytes) -> bytes:
        """A reply's body as the client is to see it; unchanged unless an engine words its own
        errors oddly (llama.cpp's context-overflow message, ``text.context_overflow``)."""
        return body

    def weights_options(self, weights_dir: "Path", variant: Any) -> dict[str, Any]:
        """The ``[models.options]`` this engine needs to find its weights at ``weights_dir``
        (``FetchWeightsStep`` wrote there, or it is to be found there once an operator's own
        download lands) — empty for an engine whose ``Options`` names nothing of the sort (it
        resolves its own weights path some other way, e.g. from ``EngineEnv.model_cache``
        inside :meth:`launch` itself). Never overrides an option ``variant.options`` already
        fixed (the catalog's own, e.g. a real HF repo id).

        ``variant`` is read structurally (``.assets``), never imported by type: a catalog
        ``ModelVariant`` is the only caller today, but ``engines`` stays free of any
        dependency on ``catalog`` either way (§3.2, same reason ``launch()`` takes a plain
        ``ServedModel`` instead)."""
        return {}

    def check_options(self, model: "ServedModel") -> Any:
        """``model``'s options as this engine's ``Options``, or ``ConfigError`` naming the
        mistake."""
        return EngineOptions(self.Options).read(model, f"model {model.id!r} ({self.name})")
