"""Putting a pinned llama.cpp build or a pinned model into a managed home.

A build is fetched (its archive, and the CUDA runtime where it has one), checked, unpacked into
a folder beside its final one, made executable, and only then renamed into place, so a build
folder that exists is a whole one. The archives are deleted once unpacked. A model is fetched
straight to its place (see :class:`~omnia_infer.managed.fetching.fetch.PinnedFetch`).
"""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path
from typing import Callable

from omnia_infer.devices import Host
from omnia_infer.managed.fetching.archive import Archive
from omnia_infer.managed.fetching.fetch import FetchError, PinnedFetch
from omnia_infer.managed.fetching.progress import Progress
from omnia_infer.managed.home import ManagedHome
from omnia_infer.managed.pins import LlamaCppBuilds, ModelCatalog


class Installer:
    """Fetches builds and models into one home."""

    def __init__(self, home: ManagedHome, *, fetch: PinnedFetch, host: Host,
                 builds: LlamaCppBuilds, catalog: ModelCatalog) -> None:
        self.home = home
        self.fetch = fetch
        self.host = host
        self.builds = builds
        self.catalog = catalog

    def engine(self, backend: str, progress: Callable[[str], Progress]) -> Path:
        """The pinned ``llama-server`` for ``backend`` on this host, fetched if it is not here;
        ``progress(name)`` gives the callback for each file fetched.

        Raises:
            FetchError: nothing is pinned for this host and backend, or a download failed.
        """
        build = self.builds.find(self.host, backend)
        if build is None:
            raise FetchError(f"no llama.cpp {backend} build is pinned for {self.host.system} "
                             f"on {self.host.arch}")
        final = self.home.build_dir(build)
        if self.home.has_build(build):
            return self.home.binary(build)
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
        """The pinned model ``model_id``, fetched if it is not here.

        Raises:
            KeyError: no model is pinned under that id.
            FetchError: the download failed or was not the pinned file.
        """
        model = self.catalog.get(model_id)
        return self.fetch.fetch(model.asset, self.home.model_file(model), progress(model.file))
