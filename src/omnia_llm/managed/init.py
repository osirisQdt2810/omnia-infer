"""``omnia-llm init``: a managed home's ``config.toml``, from a packaged preset.

The preset (``omnia_llm/presets/<mode>.toml``) holds what every managed install of that mode
shares. :class:`ManagedInit` fills in the rest for this machine: the probe for the backend the
capabilities found, a gateway port (given, or a free one) and a free engine port, the paths under
the home, the model, and the fetched llama.cpp build. The result is validated as ``serve`` will
validate it, and only then renamed into place.
"""

from __future__ import annotations

import json
import os
import socket
from importlib import resources
from pathlib import Path
from typing import Any, Optional

from omnia_llm.config import AppConfig, ConfigError
from omnia_llm.managed.capabilities import Capabilities
from omnia_llm.managed.home import ManagedHome

try:  # stdlib from 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]

#: The device probe that places a model, for each llama.cpp backend.
PROBES = {"cpu": "cpu", "metal": "apple", "cuda": "nvidia", "vulkan": "vulkan"}


def _free_port(*, besides: tuple[int, ...] = ()) -> int:
    """A loopback port nothing listens on now, other than ``besides``."""
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port not in besides:
            return port


class ManagedInit:
    """Writes a managed home's config for one mode and one pinned model."""

    def __init__(self, capabilities: Capabilities) -> None:
        self.capabilities = capabilities

    def write(self, home: ManagedHome, mode: str, model: str, port: Optional[int]) -> Path:
        """``home``'s ``config.toml`` for ``mode`` and ``model``; the gateway on ``port``, or
        on a free one.

        Raises:
            ConfigError: the mode cannot run here (with the capabilities' reason), the model is
                not pinned, or the result would not load.
        """
        support = self.capabilities.support(mode)
        if not support.supported:
            raise ConfigError(f"{mode} mode cannot run here: {support.reason} "
                              f"[{support.reason_code}]")
        try:
            pin = self.capabilities.catalog.get(model)
        except KeyError as exc:
            raise ConfigError(exc.args[0]) from None
        build = self.capabilities.builds.find(self.capabilities.host, support.backend)
        assert build is not None  # a supported mode has a build (Capabilities._buildable)
        gateway = port or _free_port()
        data = self._preset(mode)
        data["server"]["port"] = gateway
        data["paths"] = {"state": str(home.paths.state),
                         "model_cache": str(home.paths.model_cache)}
        data["devices"]["probe"] = PROBES[support.backend]
        [table] = data["models"]
        table.update(id=pin.id, port=_free_port(besides=(gateway,)),
                     # A Vulkan GPU's memory is not known: nothing would ever fit it.
                     required_mib=0 if support.backend == "vulkan" else pin.needs_mib)
        table["options"].update(model=str(home.model_file(pin)), binary=str(home.binary(build)),
                                extra_args=list(pin.server_args))
        return self._install(home, self.render(data, f"Written by omnia-llm init: {mode} mode "
                                                     f"on {support.backend}, {pin.id}."))

    @staticmethod
    def _preset(mode: str) -> dict[str, Any]:
        text = (resources.files("omnia_llm") / "presets" / f"{mode}.toml").read_text("utf-8")
        return tomllib.loads(text)

    @staticmethod
    def _install(home: ManagedHome, text: str) -> Path:
        from omnia_llm.engines import ENGINES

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

