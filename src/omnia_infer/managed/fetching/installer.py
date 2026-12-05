"""Putting a pinned llama.cpp build or a pinned model into a managed home.

A build is fetched (its archive, and the CUDA runtime where it has one), checked, unpacked into
a folder beside its final one, made executable, and only then renamed into place, so a build
folder that exists is a whole one. The archives are deleted once unpacked. A model of one file is
fetched straight to its place (see :class:`~omnia_infer.managed.fetching.fetch.PinnedFetch`); a
model of several files is fetched into a folder beside its final one and renamed into place once
every file is verified, as a build is. The CUDA libraries speech recognition loads on NVIDIA
are taken out of their pinned wheels the same way: into a folder renamed into place whole.

Before anything is downloaded, the disk is asked for the room it will take
(:class:`~omnia_infer.managed.fetching.disk.DiskSpace`): a fetch that cannot fit fails at once,
saying how much it needs, rather than part-way with a full disk.

On Linux a build is also refused before the download when this machine's glibc or libstdc++ is
older than the build needs (its pinned requirement): a build that cannot load is never fetched.
"""

from __future__ import annotations

import os
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable

from omnia_infer.devices import Host, Reason
from omnia_infer.managed.fetching.archive import Archive
from omnia_infer.managed.fetching.disk import DiskSpace
from omnia_infer.managed.fetching.fetch import FetchError, PinnedFetch
from omnia_infer.managed.fetching.progress import Progress
from omnia_infer.managed.home import ManagedHome
from omnia_infer.managed.llama_server import EngineUnusable
from omnia_infer.managed.pins import (
    CudaLibs,
    CudaLibsPins,
    LlamaCppBuild,
    LlamaCppBuilds,
    ModelCatalog,
    ModelPin,
)


class Installer:
    """Fetches builds and models into one home."""

    def __init__(self, home: ManagedHome, *, fetch: PinnedFetch, host: Host,
                 builds: LlamaCppBuilds, catalog: ModelCatalog,
                 disk: DiskSpace | None = None, cuda_libs: CudaLibsPins | None = None) -> None:
        self.home = home
        self.fetch = fetch
        self.host = host
        self.builds = builds
        self.catalog = catalog
        self.disk = disk or DiskSpace()
        self.cuda_libs = cuda_libs or CudaLibsPins()

    @classmethod
    def here(cls, home: ManagedHome) -> Installer:
        """The installer for ``home`` on this machine: the pinned builds and models, fetched
        from their pinned URLs."""
        builds = LlamaCppBuilds()
        return cls(home, fetch=PinnedFetch(), host=builds.host(), builds=builds,
                   catalog=ModelCatalog())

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

    def gpu_libs_pin(self) -> CudaLibs:
        """The CUDA libraries pinned for this host.

        Raises:
            FetchError: none are pinned for this host.
        """
        libs = self.cuda_libs.find(self.host)
        if libs is None:
            raise FetchError(f"no CUDA libraries are pinned for {self.host.system} on "
                             f"{self.host.arch}")
        return libs

    def gpu_libs_bytes(self) -> int:
        """Disk the CUDA libraries still take: 0 when they are here."""
        libs = self.gpu_libs_pin()
        return 0 if self.home.has_cuda_libs(libs) else DiskSpace.unpacked(libs.wheels)

    def model_bytes(self, model_id: str) -> int:
        """Disk the model ``model_id`` still takes: none when it is here, all of it otherwise."""
        model = self.catalog.get(model_id)
        if self.home.has_model(model):
            return 0
        # A model of several files is fetched whole, into a folder beside its final one.
        return model.size

    # --- fetching ------------------------------------------------------------------------------
    def engine(self, backend: str, progress: Callable[[str], Progress]) -> Path:
        """The pinned ``llama-server`` for ``backend`` on this host, fetched if it is not here;
        ``progress(name)`` gives the callback for each file fetched.

        Raises:
            FetchError: nothing is pinned for this host and backend, a download failed, or the
                disk has no room for it (:class:`~omnia_infer.managed.fetching.disk.DiskFull`).
            EngineUnusable: this Linux's glibc or libstdc++ is older than the build needs;
                nothing is downloaded.
        """
        build = self.build(backend)
        shortfall = build.runtime_shortfall(self.host)
        if shortfall:
            raise EngineUnusable(shortfall, Reason.GLIBC_TOO_OLD)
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
                try:
                    Archive(archive).unpack(staging)
                finally:  # an archive that would not unpack is not kept either
                    archive.unlink(missing_ok=True)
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

    def gpu_libs(self, progress: Callable[[str], Progress]) -> Path:
        """The CUDA libraries for speech recognition on NVIDIA, fetched if they are not here:
        each pinned wheel is downloaded, only its shared libraries are taken out of it, flat,
        into a folder renamed into place once all are there, and the wheel is deleted.

        Raises:
            FetchError: none are pinned for this host, a download failed, a wheel holds no
                library, or the disk has no room.
        """
        libs = self.gpu_libs_pin()
        final = self.home.cuda_libs_dir(libs)
        if self.home.has_cuda_libs(libs):
            return final
        self.disk.require(self.home.root, self.gpu_libs_bytes())
        downloads = self.home.root / "bin" / ".downloads"
        staging = final.with_name(final.name + ".partial")
        shutil.rmtree(staging, ignore_errors=True)
        try:
            staging.mkdir(parents=True)
            for wheel in libs.wheels:
                path = self.fetch.fetch(wheel, downloads / wheel.name, progress(wheel.name))
                try:
                    kept = self._libraries(path, libs, staging)
                finally:
                    path.unlink(missing_ok=True)
                if not kept:
                    raise FetchError(f"{wheel.name} holds no library")
            shutil.rmtree(final, ignore_errors=True)
            os.replace(staging, final)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return final

    @staticmethod
    def _libraries(wheel: Path, libs: CudaLibs, dest: Path) -> int:
        """Copy the wanted libraries out of ``wheel`` into ``dest`` by their bare names (so no
        member can write outside it); how many."""
        kept = 0
        with zipfile.ZipFile(wheel) as bundle:
            for member in bundle.infolist():
                if member.is_dir() or not libs.wanted(member.filename):
                    continue
                with bundle.open(member) as source, open(
                        dest / PurePosixPath(member.filename).name, "wb") as out:
                    shutil.copyfileobj(source, out)
                kept += 1
        return kept
