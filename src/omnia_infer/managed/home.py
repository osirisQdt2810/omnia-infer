"""A managed install's folder (``--home``): where its config, builds, models and state live.

    <home>/config.toml                      written by ``init``
    <home>/bin/llama.cpp/<tag>-<backend>/   a fetched llama.cpp build
    <home>/bin/cuda-libs/<tag>/             the CUDA libraries speech recognition loads
    <home>/.model-cache/gguf/<file>         a fetched text model
    <home>/.model-cache/whisper/<id>/       a fetched speech model (several files)
    <home>/state/                           tokens, settings, logs

Everything it fetched is inside it, so removing the folder removes all of it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from omnia_infer.config import AppConfig, ConfigError, ManagedConfig, PathsConfig
from omnia_infer.managed.pins import CudaLibs, LlamaCppBuild, ModelPin, PinnedAsset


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

    def config(self) -> Optional[AppConfig]:
        """The home's config, or None when there is none or it cannot be read."""
        try:
            return AppConfig.load(self.config_file, home=self.root)
        except (ConfigError, OSError, ValueError):
            return None

    def selection(self) -> Optional[ManagedConfig]:
        """What was chosen for this home (its ``[managed]`` table), or None: no config, one
        that cannot be read, or one written before 0.4 or by hand."""
        config = self.config()
        return config.managed if config is not None else None

    def legacy_selection(self, config: AppConfig,
                         text_ids: frozenset[str]) -> Optional[ManagedConfig]:
        """The selection a config ``init`` wrote before 0.4 stands for: its mode (from its probe)
        and its text model when that is one of ``text_ids`` (the pinned ones). None for a config
        that is not this home's own ``config.toml``, has a ``[managed]`` table already, or
        leaves the probe to ``auto`` (``init`` never wrote that)."""
        source = config.source
        if (config.managed is not None or source is None or not self.config_file.is_file()
                or Path(source).resolve() != self.config_file.resolve()
                or config.devices.probe == "auto"):
            return None
        text = next((m.id for m in config.models_of("text") if m.id in text_ids), "")
        return ManagedConfig.of_mode(self.probe_mode(config), text)

    def mode(self) -> str:
        """The mode this home's config serves, as 0.4 had one for the whole home: ``gpu`` when
        any chosen model runs in GPU mode, ``cpu`` when every one runs on the CPU; with none
        chosen (or for a 0.3 config), by its probe (:meth:`probe_mode`). "" when there is no
        config, or one that cannot be read."""
        config = self.config()
        if config is None:
            return ""
        chosen = config.managed.mode if config.managed is not None else ""
        return chosen or self.probe_mode(config)

    @staticmethod
    def probe_mode(config: AppConfig) -> str:
        """The mode of a config's ``[devices]`` probe: ``cpu`` for the CPU's, ``gpu`` for
        another, "" for ``auto`` (decided on the machine that serves it; ``init`` never writes
        it)."""
        probe = config.devices.probe
        if probe == "auto":
            return ""
        return "cpu" if probe == "cpu" else "gpu"

    def build_dir(self, build: LlamaCppBuild) -> Path:
        return self.root / "bin" / "llama.cpp" / f"{build.tag}-{build.backend}"

    def binary(self, build: LlamaCppBuild) -> Path:
        return self.build_dir(build) / build.binary

    def model_path(self, model: ModelPin) -> Path:
        """Where a fetched model is: its GGUF file (where 0.3 put it, so a file fetched then
        still counts), or a speech model's folder."""
        if model.engine == "llamacpp":
            return self.paths.model_cache / "gguf" / model.assets[0].name
        return self.paths.model_cache / "whisper" / model.id

    def asset_paths(self, model: ModelPin) -> list[tuple[PinnedAsset, Path]]:
        """Each of ``model``'s files, and where it goes."""
        if model.engine == "llamacpp":
            return [(model.assets[0], self.model_path(model))]
        return [(asset, self.model_path(model) / asset.path) for asset in model.assets]

    def cuda_libs_dir(self, libs: CudaLibs) -> Path:
        return self.root / "bin" / "cuda-libs" / libs.tag

    def has_cuda_libs(self, libs: CudaLibs) -> bool:
        """Fetched whole: the folder is renamed into place only once every library is in it."""
        return self.cuda_libs_dir(libs).is_dir()

    def has_build(self, build: LlamaCppBuild) -> bool:
        return self.binary(build).is_file()

    def has_model(self, model: ModelPin) -> bool:
        """Fetched whole: every file, at its pinned size. A file is renamed into place only once
        it is verified, and a folder of several only once all of them are."""
        return all(path.is_file() and path.stat().st_size == asset.size
                   for asset, path in self.asset_paths(model))
