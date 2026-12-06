"""The whole configuration: one TOML file (``configs/*.toml``) read into typed objects.

Relative paths resolve against the deployment's HOME, not the working directory, so a service
started from anywhere finds the same state (see :mod:`~omnia_infer.config.home`).
Unknown sections, keys, engines or device probes are errors at startup — a typo that silently
falls back to a default is a model that quietly never runs.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Optional

from omnia_infer.config.errors import ConfigError
from omnia_infer.config.home import ROOT
from omnia_infer.config.reader import SectionReader
from omnia_infer.config.sections import (
    DevicesConfig,
    ManagedConfig,
    ModelSpec,
    PathsConfig,
    ServerConfig,
)

try:  # stdlib from 3.11; the reference box runs 3.10, where the same parser is `tomli`
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]

#: The tables a config file may hold.
_SECTIONS = frozenset({"server", "paths", "devices", "models", "managed"})


@dataclasses.dataclass(frozen=True)
class AppConfig:
    server: ServerConfig
    paths: PathsConfig
    devices: DevicesConfig
    models: tuple[ModelSpec, ...]
    source: Optional[Path] = None
    #: The folder relative paths resolved against (see :func:`resolve_home`).
    home: Path = ROOT
    #: A managed home's selection; None for a config written by hand.
    managed: Optional[ManagedConfig] = None

    @classmethod
    def load(cls, path: Path, *, home: Path = ROOT) -> "AppConfig":
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"no config file at {path}")
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data, source=path, home=home)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: Optional[Path] = None,
                  home: Path = ROOT) -> "AppConfig":
        """``data`` as a config; its relative ``[paths]`` resolve against ``home``."""
        unknown = set(data) - _SECTIONS
        if unknown:
            raise ConfigError(f"unknown section(s): {', '.join(sorted(unknown))}")
        reader = SectionReader()
        server = reader.server(data.get("server", {}))
        paths = reader.paths(data.get("paths", {}), home)
        devices = reader.devices(data.get("devices", {}))
        managed = reader.managed(data["managed"]) if "managed" in data else None
        models = tuple(reader.model(raw, i) for i, raw in enumerate(data.get("models", [])))
        if not models and managed is None:
            # A managed home may have no model chosen yet; a config written by hand that serves
            # nothing is a mistake.
            raise ConfigError("no [[models]] configured — there is nothing to serve")
        cls._check_unique(models, server.port)
        return cls(server, paths, devices, models, source, home, managed)

    @staticmethod
    def _check_unique(models: tuple[ModelSpec, ...], gateway_port: int) -> None:
        """No two models share an id, and no two listeners a port — 0 (unset: nothing reads a
        hand model's own port any more) names no listener, so it is never a collision."""
        seen: set[str] = set()
        ports: set[int] = {gateway_port}
        for model in models:
            if model.id in seen:
                raise ConfigError(f"two models are called {model.id!r}")
            if model.port and model.port in ports:
                raise ConfigError(f"model {model.id!r}: port {model.port} is already in use")
            seen.add(model.id)
            if model.port:
                ports.add(model.port)

    def models_of(self, kind: str) -> list[ModelSpec]:
        return [m for m in self.models if m.kind == kind]
