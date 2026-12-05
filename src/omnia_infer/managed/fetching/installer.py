"""Putting a pinned llama.cpp build or a pinned model into a managed home.

A build is fetched (its archive, and the CUDA runtime where it has one), checked, unpacked into
a folder beside its final one, made executable, and only then renamed into place, so a build
folder that exists is a whole one. The archives are deleted once unpacked. A model of one file is
fetched straight to its place (see :class:`~omnia_infer.managed.fetching.fetch.PinnedFetch`); a
model of several files is fetched into a folder beside its final one and renamed into place once
every file is verified, as a build is.

Before anything is downloaded, the disk is asked for the room it will take
(:class:`~omnia_infer.managed.fetching.disk.DiskSpace`): a fetch that cannot fit fails at once,
saying how much it needs, rather than part-way with a full disk.
"""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path
from typing import Callable

from omnia_infer.devices import Host
from omnia_infer.managed.fetching.archive import Archive
from omnia_infer.managed.fetching.disk import DiskSpace
from omnia_infer.managed.fetching.fetch import FetchError, PinnedFetch
from omnia_infer.managed.fetching.progress import Progress
from omnia_infer.managed.home import ManagedHome
from omnia_infer.managed.pins import LlamaCppBuild, LlamaCppBuilds, ModelCatalog, ModelPin


class Installer:
    """Fetches builds and models into one home."""

    def __init__(self, home: ManagedHome, *, fetch: PinnedFetch, host: Host,
                 builds: LlamaCppBuilds, catalog: ModelCatalog,
                 disk: DiskSpace | None = None) -> None:
        self.home = home
        self.fetch = fetch
        self.host = host
        self.builds = builds
        self.catalog = catalog
        self.disk = disk or DiskSpace()

    # --- what is missing, and the room it takes ------------------------------------------------
    def build(self, backend: str) -> LlamaCppBuild:
        """The pinned build for ``backend`` on this host.

        Raises:
            FetchError: nothing is pinned for this host and backend.
        """
        build = self.builds.find(self.host, backend)
        if build is None:
            raise FetchError(f"no llama.cpp {backend} build is pinned for {self.host.system} "
                             f"on {self.host.arch}")
        return build

    def engine_bytes(self, backend: str) -> int:
        """Disk the build for ``backend`` still takes: 0 when it is here."""
        build = self.build(backend)
        return 0 if self.home.has_build(build) else DiskSpace.unpacked(build.assets)

    def model_bytes(self, model_id: str) -> int:
        """Disk the model ``model_id`` still takes: the files not yet here."""
        model = self.catalog.get(model_id)
        return sum(asset.size for asset, path in self.home.asset_paths(model)
                   if not (path.is_file() and path.stat().st_size == asset.size))

    # --- fetching ------------------------------------------------------------------------------
    def engine(self, backend: str, progress: Callable[[str], Progress]) -> Path:
        """The pinned ``llama-server`` for ``backend`` on this host, fetched if it is not here;
        ``progress(name)`` gives the callback for each file fetched.

        Raises:
            FetchError: nothing is pinned for this host and backend, a download failed, or the
                disk has no room for it (:class:`~omnia_infer.managed.fetching.disk.DiskFull`).
        """
        build = self.build(backend)
        if self.home.has_build(build):
            return self.home.binary(build)
        self.disk.require(self.home.root, self.engine_bytes(backend))
        final = self.home.build_dir(build)
        downloads = self.home.root / "bin" / ".downloads"
        staging = final.with_name(final.name + ".partial")
        shutil.rmtree(staging, ignore_errors=True)
        try:
            for asset in build.assets:
                archive = self.fetch.fetch(asset, downloads / asset.name, progress(asset.name))
                Archive(archive).unpack(staging)
                archive.unlink()
            binary = staging / build.binary
            if not binary.is_file():
                raise FetchError(f"{build.archive.name} has no {build.binary}")
            binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            shutil.rmtree(final, ignore_errors=True)
            os.replace(staging, final)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return self.home.binary(build)

    def model(self, model_id: str, progress: Callable[[str], Progress]) -> Path:
        """The pinned model ``model_id``, fetched if it is not here: its file, or its folder.

        Raises:
            KeyError: no model is pinned under that id.
            FetchError: a download failed or was not the pinned file, or the disk has no room.
        """
        model = self.catalog.get(model_id)
        final = self.home.model_path(model)
        if self.home.has_model(model):
            return final
        self.disk.require(self.home.root, self.model_bytes(model_id))
        if model.engine == "llamacpp":
            asset = model.assets[0]
            return self.fetch.fetch(asset, final, progress(asset.name))
        return self._folder(model, final, progress)

    def _folder(self, model: ModelPin, final: Path,
                progress: Callable[[str], Progress]) -> Path:
        """A model of several files, fetched beside ``final`` and renamed into place whole."""
        staging = final.with_name(final.name + ".partial")
        shutil.rmtree(staging, ignore_errors=True)
        try:
            for asset in model.assets:
                self.fetch.fetch(asset, staging / asset.path, progress(asset.path))
            shutil.rmtree(final, ignore_errors=True)
            os.replace(staging, final)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return final
