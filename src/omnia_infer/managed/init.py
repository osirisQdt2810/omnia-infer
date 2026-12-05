"""``omnia-infer init``: a managed home's ``config.toml``, from a packaged preset and a selection.

The preset (``omnia_infer/presets/<mode>.toml``) holds what every managed install of that mode
shares, and each engine's options there. :class:`ManagedInit` fills in the rest for this machine
and this :class:`Selection`: the probe for the backend the capabilities found, a gateway port
(given, kept, or a free one), the paths under the home, the ``[managed]`` table, and one
``[[models]]`` per selected model, each on a fresh free engine port. A selection may be empty: the
gateway then serves no model until one is chosen (``init --text``, or ``PUT /setup``).

Re-run on a home that has a config, it keeps what an operator may have tuned there: the
gateway's host, port, idle timeout and busy-CPU threshold, and the devices' ``exclusive`` and
``single_device``. The result is validated as ``serve`` will validate it, and only then renamed
into place.

The llama-server is the capabilities' choice
(:class:`~omnia_infer.managed.llama_server.LlamaServers`): an operator's own is written to
``[managed] llamacpp_binary``, so every later ``init`` and ``PUT /setup`` keeps it.
"""

from __future__ import annotations

import dataclasses
import json
import os
import socket
from importlib import resources
from pathlib import Path
from typing import Any, Optional

from omnia_infer.config import AppConfig, ConfigError
from omnia_infer.managed.capabilities import Capabilities
from omnia_infer.managed.home import ManagedHome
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


def _free_port(*, besides: tuple[int, ...] = ()) -> int:
    """A loopback port nothing listens on now, other than ``besides``."""
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port not in besides:
            return port


@dataclasses.dataclass(frozen=True)
class Selection:
    """What a managed home serves: a mode, and the pinned models chosen for it."""

    mode: str
    text: str = ""
    stt: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "text": self.text, "stt": list(self.stt)}


class ManagedInit:
    """Writes a managed home's config for one mode and a selection of pinned models."""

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
            ConfigError: the mode cannot run here (with the capabilities' reason), a model is
                not pinned or is of the wrong kind, or the result would not load.
        """
        support = self.capabilities.support(selection.mode)
        if not support.supported:
            raise ConfigError(f"{selection.mode} mode cannot run here: {support.reason} "
                              f"[{support.reason_code}]")
        text = self._pin(selection.text, "text") if selection.text else None
        speech = [self._pin(model_id, "stt") for model_id in dict.fromkeys(selection.stt)]
        previous = home.config() if keep else None
        if shared is None:
            shared = bool(previous and previous.managed and previous.managed.shared)
        data = self._preset(selection.mode)
        options = data.pop("options", {})
        data["paths"] = {"state": str(home.paths.state),
                         "model_cache": str(home.paths.model_cache)}
        data["devices"]["probe"] = PROBES[support.backend]
        if previous is not None:
            for section, keys in _KEPT.items():
                kept = getattr(previous, section)
                data[section].update({key: getattr(kept, key) for key in keys})
        if shared:
            data["devices"].update(exclusive=False, single_device=True)
        if port:
            data["server"]["port"] = port
        data["server"].setdefault("port", _free_port())
        data["managed"] = {"mode": selection.mode, "text": text.id if text else "",
                           "stt": [pin.id for pin in speech], "shared": shared}
        if self.capabilities.servers.configured:
            # Written only when set: a config without it still loads in 0.4.0.
            data["managed"]["llamacpp_binary"] = self.capabilities.servers.configured
        taken = [data["server"]["port"]]
        models = []
        if text is not None:
            models.append(self._text(home, text, support.backend, options, taken))
        models += [self._speech(home, pin, selection.mode, options, taken) for pin in speech]
        data["models"] = models
        names = ", ".join([p.id for p in ([text] if text else []) + speech]) or "no model yet"
        return self._install(home, self.render(
            data, f"Written by omnia-infer init: {selection.mode} mode on {support.backend}, "
                  f"{names}."))

    def selection_of(self, home: ManagedHome) -> Optional[Selection]:
        """What ``home`` was set up with: its ``[managed]`` table, or for a 0.3 config its mode
        and its one pinned text model. None when it has no readable config."""
        config = home.config()
        if config is None:
            return None
        if config.managed is not None:
            m = config.managed
            return Selection(m.mode, m.text, m.stt)
        known = frozenset(pin.id for pin in self.capabilities.catalog.of_kind("text"))
        legacy = home.legacy_selection(config, known)
        return Selection(legacy.mode, legacy.text) if legacy is not None else None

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
              taken: list[int]) -> dict[str, Any]:
        server = self.capabilities.servers.choose(backend)
        # A supported mode has a llama-server that runs (Capabilities._buildable).
        assert server.usable and (server.local is not None or server.build is not None)
        if server.local is not None:
            binary, libraries = server.local.path, {}
        else:
            binary, libraries = home.binary(server.build), self._library_path(home, server.build)
        runs_on = "cpu" if backend == "cpu" else "gpu"
        engine = {**options.get("llamacpp", {}), "model": str(home.model_path(pin)),
                  "binary": str(binary), "extra_args": list(pin.server_args), **libraries}
        return self._model(pin, runs_on, engine, taken)

    def _speech(self, home: ManagedHome, pin: ModelPin, mode: str, options: dict,
                taken: list[int]) -> dict[str, Any]:
        runs_on = self.capabilities.runs_on(pin, mode)
        engine = {**options.get("faster_whisper", {}), "model": str(home.model_path(pin))}
        if runs_on == "cpu":
            engine["compute_type"] = "int8"
        libs = self.capabilities.cuda_libs.find(self.capabilities.host)
        if runs_on == "gpu" and libs is not None and home.has_cuda_libs(libs):
            engine["cuda_libs"] = str(home.cuda_libs_dir(libs))
        return self._model(pin, runs_on, engine, taken)

    @staticmethod
    def _library_path(home: ManagedHome, build: LlamaCppBuild) -> dict[str, Any]:
        """Where the build's own runtime libraries were unpacked, when they are not beside its
        server (Linux's CUDA runtime)."""
        if not build.library_dirs:
            return {}
        return {"library_path": [str(home.build_dir(build) / d) for d in build.library_dirs]}

    @staticmethod
    def _model(pin: ModelPin, runs_on: str, options: dict, taken: list[int]) -> dict[str, Any]:
        port = _free_port(besides=tuple(taken))
        taken.append(port)
        return {"id": pin.id, "kind": pin.kind, "engine": pin.engine, "port": port,
                "required_mib": pin.needs(runs_on).needs_mib, "options": options}

    # --- the file ------------------------------------------------------------------------------
    @staticmethod
    def _preset(mode: str) -> dict[str, Any]:
        text = (resources.files("omnia_infer") / "presets" / f"{mode}.toml").read_text("utf-8")
        return tomllib.loads(text)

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
                engine.check_platform(spec, config.devices.probe)
                engine.check_options(spec)
            os.replace(staged, home.config_file)
        finally:
            staged.unlink(missing_ok=True)
        return home.config_file

    @staticmethod
    def render(data: dict[str, Any], comment: str) -> str:
        """``data`` (tables of plain values, and ``[[models]]`` with an options table) as TOML."""
        lines = [f"# {comment}", ""]
        for section, table in data.items():
            if section != "models":
                lines += [f"[{section}]", *(f"{k} = {_value(v)}" for k, v in table.items()), ""]
        for model in data.get("models", []):
            lines.append("[[models]]")
            lines += [f"{k} = {_value(v)}" for k, v in model.items() if not isinstance(v, dict)]
            for key, table in model.items():
                if isinstance(table, dict):
                    lines += [f"[models.{key}]",
                              *(f"{k} = {_value(v)}" for k, v in table.items())]
            lines.append("")
        return "\n".join(lines)


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        # A TOML basic string takes JSON's escapes, Windows' backslashes included.
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_value(item) for item in value) + "]"
    raise TypeError(f"no TOML for {value!r}")
