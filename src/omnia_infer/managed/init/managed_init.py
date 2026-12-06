"""``omnia-infer init``: a managed home's ``config.toml``, from the presets and a selection.

A preset (``omnia_infer/presets/<mode>.toml``) holds what every managed install of that mode
shares, and each engine's options there. :class:`ManagedInit` fills in the rest for this machine
and this :class:`Selection`, whose every model has its own mode: the probe for the backend the
capabilities found (the GPU's when any model runs in GPU mode), a gateway port (given, kept, or a
free one), the paths under the home, the ``[managed]`` table, and one ``[[models]]`` per selected
model, each on a fresh free engine port, with its mode's options. A model that runs on the CPU
while the config's probe is the GPU's names the CPU's probe itself (``probe = "cpu"``): a text
model on the GPU and a speech model on the CPU are served side by side. A selection may be empty:
the gateway then serves no model until one is chosen (``init --text``, or ``PUT /setup``).

Re-run on a home that has a config, it keeps what an operator may have tuned there: the
gateway's host, port, idle timeout and busy-CPU threshold, the devices' ``exclusive`` and
``single_device``, and a text model's ``ctx_size`` raised above its pin's. The result is
validated as ``serve`` will validate it, and only then renamed into place.

The llama-server is the capabilities' choice for the backend of each text model's mode
(:class:`~omnia_infer.managed.llama_server.LlamaServers`): an operator's own is written to
``[managed] llamacpp_binary``, so every later ``init`` and ``PUT /setup`` keeps it.
"""

from __future__ import annotations

import os
from importlib import resources
from pathlib import Path
from typing import Any, Optional

from omnia_infer.config import AppConfig, ConfigError
from omnia_infer.devices import Support
from omnia_infer.engines.process import LoopbackPort
from omnia_infer.managed.capabilities import Capabilities, ModeRefused
from omnia_infer.managed.home import ManagedHome
from omnia_infer.managed.init.selection import Selection
from omnia_infer.managed.init.toml_writer import TomlWriter
from omnia_infer.managed.modes import ModeSupport
from omnia_infer.managed.pins import LlamaCppBuild, ModelPin

try:  # stdlib from 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]

#: The device probe that places a model, for each llama.cpp backend.
PROBES = {"cpu": "cpu", "metal": "apple", "cuda": "nvidia", "vulkan": "vulkan"}
#: What a re-``init`` keeps of an existing config, per section.
_KEPT = {"server": ("host", "port", "idle_timeout_minutes", "cpu_busy_load"),
         "devices": ("exclusive", "single_device")}


class ManagedInit:
    """Writes a managed home's config for a selection of pinned models, each in its mode."""

    def __init__(self, capabilities: Capabilities) -> None:
        self.capabilities = capabilities

    def write(self, home: ManagedHome, selection: Selection, port: Optional[int], *,
              shared: Optional[bool] = None, keep: bool = True) -> Path:
        """``home``'s ``config.toml`` for ``selection``; the gateway on ``port``, or (with
        ``keep``) where it was, or on a free one.

        Args:
            shared: A server other people's work shares: ``exclusive = false`` and
                ``single_device = true``. None keeps what the home had (a desktop, at first).
            keep: Keep what the existing config's operator may have tuned (see the module).

        Raises:
            ConfigError: a model's mode cannot run here (naming its kind, with the
                capabilities' reason), a model is not pinned or is of the wrong kind, or the
                result would not load.
        """
        try:
            supports = self.capabilities.supports(selection.modes())
        except ModeRefused as exc:
            raise ConfigError(str(exc)) from None
        text = self._pin(selection.text.model, "text") if selection.text else None
        speech = [(self._pin(c.model, "stt"), c.mode) for c in selection.stt]
        previous = home.config() if keep else None
        if shared is None:
            shared = bool(previous and previous.managed and previous.managed.shared)
        data = self._preset(selection.mode)
        data.pop("options", None)
        data["paths"] = {"state": str(home.paths.state),
                         "model_cache": str(home.paths.model_cache)}
        probe = PROBES[supports[selection.mode].backend]
        data["devices"]["probe"] = probe
        if previous is not None:
            for section, keys in _KEPT.items():
                kept = getattr(previous, section)
                data[section].update({key: getattr(kept, key) for key in keys})
        if shared:
            data["devices"].update(exclusive=False, single_device=True)
        if port:
            data["server"]["port"] = port
        data["server"].setdefault("port", LoopbackPort.any_free())
        data["managed"] = selection.managed(
            shared=shared, llamacpp_binary=self.capabilities.servers.configured).to_dict()
        taken = [data["server"]["port"]]
        models = []
        if text is not None:
            mode = selection.text.mode
            models.append(self._text(home, text, supports[mode].backend,
                                     self._options(mode), taken, self._kept_ctx(previous, text)))
        models += [self._speech(home, pin, mode, supports[mode], self._options(mode), taken)
                   for pin, mode in speech]
        for model in models:  # a model the config's probe does not place names its own
            if model["probe"] == probe:
                del model["probe"]
        data["models"] = models
        names = ", ".join(f"{c.model} ({c.mode})" for _kind, c in selection.choices)
        return self._install(home, TomlWriter.render(
            data, f"Written by omnia-infer init: {names or 'no model yet'}; devices: "
                  f"{probe}."))

    def selection_of(self, home: ManagedHome) -> Optional[Selection]:
        """What ``home`` was set up with: its ``[managed]`` table, or for a 0.3 config its mode
        and its one pinned text model. None when it has no readable config."""
        config = home.config()
        if config is None:
            return None
        if config.managed is not None:
            return Selection.of(config.managed, home.probe_mode(config))
        known = frozenset(pin.id for pin in self.capabilities.catalog.of_kind("text"))
        legacy = home.legacy_selection(config, known)
        return Selection.of(legacy, home.probe_mode(config)) if legacy is not None else None

    # --- one model each ------------------------------------------------------------------------
    def _pin(self, model_id: str, kind: str) -> ModelPin:
        try:
            pin = self.capabilities.catalog.get(model_id)
        except KeyError as exc:
            raise ConfigError(exc.args[0]) from None
        if pin.kind != kind:
            raise ConfigError(f"{model_id!r} is a {pin.kind} model, not a {kind} model")
        return pin

    def _text(self, home: ManagedHome, pin: ModelPin, backend: str, options: dict,
              taken: list[int], kept_ctx: int = 0) -> dict[str, Any]:
        """A text model on the llama-server of ``backend``, its mode's, with its own context
        size, or a larger one an operator set for it (``kept_ctx``)."""
        server = self.capabilities.servers.choose(backend)
        # A supported mode has a llama-server that runs (ModeSupport.answers).
        assert server.usable and (server.local is not None or server.build is not None)
        if server.local is not None:
            binary, libraries = server.local.path, {}
        else:
            binary, libraries = home.binary(server.build), self._library_path(home, server.build)
        runs_on = "cpu" if backend == "cpu" else "gpu"
        engine = {**options.get("llamacpp", {}), "model": str(home.model_path(pin)),
                  "binary": str(binary), "extra_args": list(pin.server_args), **libraries}
        if pin.ctx_size or kept_ctx:
            engine["ctx_size"] = max(pin.ctx_size, kept_ctx)
        return self._model(pin, runs_on, engine, taken, PROBES[backend])

    @staticmethod
    def _kept_ctx(previous: Optional[AppConfig], pin: ModelPin) -> int:
        """The context size the existing config gives ``pin``'s model, which an operator may have
        raised by hand (``ctx_size`` in its options); 0 for none."""
        spec = next((m for m in previous.models if m.id == pin.id), None) if previous else None
        ctx = spec.options.get("ctx_size", 0) if spec is not None else 0
        return ctx if isinstance(ctx, int) and not isinstance(ctx, bool) else 0

    def _speech(self, home: ManagedHome, pin: ModelPin, mode: str, support: Support,
                options: dict, taken: list[int]) -> dict[str, Any]:
        """A speech model in ``mode``, which ``support`` says runs here."""
        runs_on = ModeSupport.runs_on(pin.engine, mode, support)
        engine = {**options.get("faster_whisper", {}), "model": str(home.model_path(pin))}
        if runs_on == "cpu":
            engine["compute_type"] = "int8"
        libs = self.capabilities.cuda_libs.find(self.capabilities.host)
        if runs_on == "gpu" and libs is not None and home.has_cuda_libs(libs):
            engine["cuda_libs"] = str(home.cuda_libs_dir(libs))
        # Chosen in CPU mode, on the CPU's probe: beside GPU models, it never takes their turn.
        # In GPU mode it stays on the GPU's probe, as 0.4 placed it, even where it computes on
        # the CPU (Metal, Vulkan, ROCm): Apple's unified memory is then still counted as one
        # pool, and the engine reports it as not on the GPU, so a GPU stop leaves it serving.
        return self._model(pin, runs_on, engine, taken, PROBES[support.backend])

    @staticmethod
    def _library_path(home: ManagedHome, build: LlamaCppBuild) -> dict[str, Any]:
        """Where the build's own runtime libraries were unpacked, when they are not beside its
        server (Linux's CUDA runtime)."""
        if not build.library_dirs:
            return {}
        return {"library_path": [str(home.build_dir(build) / d) for d in build.library_dirs]}

    @staticmethod
    def _model(pin: ModelPin, runs_on: str, options: dict, taken: list[int],
               probe: str) -> dict[str, Any]:
        port = LoopbackPort.any_free(besides=tuple(taken))
        taken.append(port)
        return {"id": pin.id, "kind": pin.kind, "engine": pin.engine, "port": port,
                "required_mib": pin.needs(runs_on).needs_mib, "probe": probe,
                "options": options}

    # --- the file ------------------------------------------------------------------------------
    @staticmethod
    def _preset(mode: str) -> dict[str, Any]:
        text = (resources.files("omnia_infer") / "presets" / f"{mode}.toml").read_text("utf-8")
        return tomllib.loads(text)

    def _options(self, mode: str) -> dict[str, Any]:
        """Each engine's options for a model in ``mode``: its preset's."""
        return self._preset(mode).get("options", {})

    @staticmethod
    def _install(home: ManagedHome, text: str) -> Path:
        from omnia_infer.engines import ENGINES

        home.root.mkdir(parents=True, exist_ok=True)
        staged = home.config_file.with_name(home.config_file.name + ".tmp")
        staged.write_text(text, encoding="utf-8")
        try:
            config = AppConfig.load(staged, home=home.root)
            for spec in config.models:  # as `serve` checks them
                engine = ENGINES.get(spec.engine)
                engine.check_platform(spec, spec.probe or config.devices.probe)
                engine.check_options(spec)
            os.replace(staged, home.config_file)
        finally:
            staged.unlink(missing_ok=True)
        return home.config_file
