"""``ModelInstaller``: a model and a mode -> the steps and sizes for ``prepare`` (engine env +
GPU runtime) and for ``fetch`` (weights, at selection).

The two are deliberately separate methods with disjoint collaborators (§2.6, D7):
:meth:`prepare` only ever touches an :class:`~omnia_infer.inference.install.engine.
EngineInstaller`, never a fetcher; :meth:`fetch` only ever touches a
:class:`~omnia_infer.inference.install.fetch.pinned.PinnedFetch`, never an installer. A test can
inject a "fails if touched" fake for either and prove the other path never reaches it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from omnia_infer.inference.engines.launch import EngineEnv
from omnia_infer.inference.install.disk_space import DiskSpace
from omnia_infer.inference.install.engine import EngineInstaller
from omnia_infer.inference.install.fetch.pinned import (
    CombinedProgress,
    FetchProgress,
    PinnedFetch,
    no_progress,
)

if TYPE_CHECKING:
    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.catalog.models import ModelVariant
    from omnia_infer.inference.engines.requirements import InstallPlan


class ModelInstaller:
    def __init__(self, engine_installer: Optional[EngineInstaller] = None,
                fetch: Optional[PinnedFetch] = None,
                disk_space: Optional[DiskSpace] = None) -> None:
        self._engine_installer = engine_installer
        self._fetch = fetch
        self._disk_space = disk_space or DiskSpace()

    def prepare(self, engine_name: str, plan: "InstallPlan", env: "Environment", *,
               progress: FetchProgress = no_progress,
               cancelled: Callable[[], bool] = lambda: False) -> EngineEnv:
        """The engine's environment (+ shared GPU runtime) for ``plan`` — never a model's
        weights."""
        assert self._engine_installer is not None, "prepare() needs an EngineInstaller"
        return self._engine_installer.install(engine_name, plan, env, progress=progress,
                                              cancelled=cancelled)

    def fetch(self, variant: "ModelVariant", mode, dest_dir: Path, *,
             progress: FetchProgress = no_progress,
             cancelled: Callable[[], bool] = lambda: False) -> None:
        """``variant``'s pinned assets into ``dest_dir`` — never an engine's environment. A
        file already there at its pinned size is verified (sha256) rather than downloaded, so
        the disk only needs room for the files that are not."""
        assert self._fetch is not None, "fetch() needs a PinnedFetch"
        missing_bytes = sum(asset.size for asset in variant.assets
                            if not asset.sized_in(dest_dir))
        self._disk_space.require(dest_dir, missing_bytes)
        overall = CombinedProgress(progress, [asset.size for asset in variant.assets])
        for index, asset in enumerate(variant.assets):
            dest = dest_dir / (asset.path or asset.name)
            self._fetch.fetch(asset, dest, overall.part(index), cancelled=cancelled)
