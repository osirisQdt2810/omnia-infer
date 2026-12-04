"""A managed install's folder (``--home``): where its config, builds, models and state live.

    <home>/config.toml                  written by ``init``
    <home>/bin/llama.cpp/<tag>-<backend>/   a fetched llama.cpp build
    <home>/.model-cache/gguf/<file>     a fetched model
    <home>/state/                       tokens, settings, logs

Everything it fetched is inside it, so removing the folder removes all of it.
"""

from __future__ import annotations

from pathlib import Path

from omnia_llm.config import AppConfig, ConfigError, PathsConfig
from omnia_llm.managed.builds import LlamaCppBuild
from omnia_llm.managed.catalog import ModelPin


class ManagedHome:
    """The layout of one managed home."""

    CONFIG = "config.toml"

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @property
    def paths(self) -> PathsConfig:
        return PathsConfig.under(self.root)

    @property
    def config_file(self) -> Path:
        return self.root / self.CONFIG

    @property
    def managed(self) -> bool:
        """Whether ``init`` has written this home's config."""
        return self.config_file.is_file()

    def mode(self) -> str:
        """The mode this home's config serves: ``cpu`` when it names the CPU probe, ``gpu`` when
        it names another. "" when there is no config, one that cannot be read, or one that
        leaves the probe to ``auto``: that is decided on the machine that serves it, and ``init``
        never writes it."""
        try:
            probe = AppConfig.load(self.config_file, home=self.root).devices.probe
        except (ConfigError, OSError, ValueError):
            return ""
        if probe == "auto":
            return ""
        return "cpu" if probe == "cpu" else "gpu"

    def build_dir(self, build: LlamaCppBuild) -> Path:
        return self.root / "bin" / "llama.cpp" / f"{build.tag}-{build.backend}"

    def binary(self, build: LlamaCppBuild) -> Path:
        return self.build_dir(build) / build.binary

    def model_file(self, model: ModelPin) -> Path:
        return self.paths.model_cache / "gguf" / model.file

    def has_build(self, build: LlamaCppBuild) -> bool:
        return self.binary(build).is_file()

    def has_model(self, model: ModelPin) -> bool:
        """Fetched whole: a download is renamed into place only once it is verified."""
        path = self.model_file(model)
        return path.is_file() and path.stat().st_size == model.size
