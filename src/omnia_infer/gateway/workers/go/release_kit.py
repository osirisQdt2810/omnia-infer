"""Our own program out of its platform's release kit.

A release publishes one kit per platform, ``omnia-infer-<version>-<os>-<arch>.zip``: omnia-infer's
own wheel, that platform's native files (the gateway worker) and a ``bundle.json``
(D39). On first need the kit is downloaded once per version into ``<bin>/native/<version>/`` and
kept there; each member is then extracted (stdlib ``zipfile``, never a zip tool) beside it, on
its own first need, and verified by its pinned size and SHA-256, the kit having no pin of its
own. The folder ``OMNIA_INFER_ARTIFACTS_DIR`` names is read first: the kit itself, by its file
name (one file for an offline host), or a member's own file, loose (an unreleased
build).

Holds: ``PinnedBundle``, ``BundleMember``, ``BundleFetcher``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable, ClassVar, Optional

from omnia_infer import envs
from omnia_infer.library.install.fetch.pinned import (
    FetchError,
    FetchProgress,
    PinnedFetch,
    no_progress,
)

#: How much is read and hashed at a time.
_CHUNK = 1024 * 1024


@dataclasses.dataclass(frozen=True)
class PinnedBundle:
    """One platform's release kit (``[[bundle]]``, D39): the zip a release publishes per
    platform, holding omnia-infer's wheel and that platform's native files. It has no SHA-256
    of its own (it holds the wheel these pins are generated into): each member taken from it
    is verified instead (``BundleMember``)."""

    #: The omnia-infer release it is published at.
    version: str
    url: str

    @property
    def name(self) -> str:
        """Its file name, the URL's last part."""
        return self.url.split("?")[0].rsplit("/", 1)[-1]


@dataclasses.dataclass(frozen=True)
class BundleMember:
    """A file of ours inside a release kit, pinned by its path there, SHA-256 and size: built
    reproducibly, so they are known before the release publishes it."""

    bundle: PinnedBundle
    path: str
    sha256: str
    size: int

    @property
    def name(self) -> str:
        """Its file name, the path's last part."""
        return PurePosixPath(self.path).name

    @property
    def version(self) -> str:
        """The omnia-infer release its kit is published at."""
        return self.bundle.version


class BundleFetcher:
    """Members of release kits, each fetched, extracted and verified once per version."""

    #: Where the kits and their extracted members are kept, under the home's ``bin/``.
    FOLDER: ClassVar[str] = "native"
    #: The knob naming a folder of released files (an offline host).
    ARTIFACTS_ENV: ClassVar[str] = "OMNIA_INFER_ARTIFACTS_DIR"

    def __init__(self, bin_dir: Path, fetch: Optional[PinnedFetch] = None,
                 artifacts_dir: Optional[Path] = None) -> None:
        """``fetch``: how a kit is downloaded (the network's when None); ``artifacts_dir``: the
        offline folder (``OMNIA_INFER_ARTIFACTS_DIR``'s when None)."""
        self._bin_dir = bin_dir
        self._fetch = fetch
        offline = envs.OMNIA_INFER_ARTIFACTS_DIR
        self._artifacts_dir = artifacts_dir or (Path(offline) if offline else None)

    def folder(self, version: str) -> Path:
        """Where version ``version``'s kit and members are kept."""
        return self._bin_dir / self.FOLDER / version

    def member(self, member: BundleMember, progress: FetchProgress = no_progress,
               cancelled: Callable[[], bool] = lambda: False) -> Path:
        """``member``'s file, verified: kept from an earlier call, else taken from the offline
        folder, else extracted from its kit (downloaded first when not kept).

        Raises:
            FetchError: it cannot be had (offline with neither the kit nor the file, a kit
                without it), or what was had is not the pinned file.
        """
        target = self.folder(member.version) / member.path
        if self._verified(target, member):
            progress(member.size, member.size)
            return target
        loose = self._offline(member.name)
        if loose is not None:
            if not self._verified(loose, member):
                raise FetchError(f"{loose} is not the pinned {member.name}: its size or "
                                 f"SHA-256 does not match {member.sha256}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(loose, target)
            return target
        kit = self._offline(member.bundle.name)
        downloaded = kit is None
        if kit is None:
            kit = self._download(member.bundle, progress, cancelled)
        try:
            self._extract(kit, member, target)
        except FetchError:
            if downloaded:
                kit.unlink(missing_ok=True)  # the next attempt downloads it afresh
            raise
        return target

    def _download(self, bundle: PinnedBundle, progress: FetchProgress,
                  cancelled: Callable[[], bool]) -> Path:
        kit = self.folder(bundle.version) / bundle.name
        if kit.is_file():
            return kit
        try:
            return (self._fetch or PinnedFetch()).download(bundle.url, kit, progress, cancelled)
        except FetchError as exc:
            raise FetchError(f"the release kit {bundle.name} could not be fetched from "
                             f"{bundle.url} ({exc}); on a host with no network, put it in the "
                             f"folder {self.ARTIFACTS_ENV} names") from exc

    @staticmethod
    def _extract(kit: Path, member: BundleMember, target: Path) -> None:
        """``member`` out of ``kit`` into ``target``, kept only when it is the pinned file."""
        part = target.with_name(target.name + ".part")
        try:
            with zipfile.ZipFile(kit) as archive:
                info = archive.getinfo(member.path)
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with archive.open(info) as source, open(part, "wb") as out:
                    for chunk in iter(lambda: source.read(_CHUNK), b""):
                        digest.update(chunk)
                        out.write(chunk)
        except KeyError:
            raise FetchError(f"{kit.name} holds no {member.path}") from None
        except (zipfile.BadZipFile, OSError) as exc:
            part.unlink(missing_ok=True)
            raise FetchError(f"{kit.name} cannot be read as a zip: {exc}") from None
        if (part.stat().st_size, digest.hexdigest()) != (member.size, member.sha256):
            part.unlink(missing_ok=True)
            raise FetchError(f"{member.path} in {kit.name} is not the pinned file: its size or "
                             f"SHA-256 does not match {member.sha256}")
        os.replace(part, target)

    def _offline(self, name: str) -> Optional[Path]:
        if self._artifacts_dir is None:
            return None
        path = self._artifacts_dir / name
        return path if path.is_file() else None

    @staticmethod
    def _verified(path: Path, member: BundleMember) -> bool:
        """Whether ``path`` is the pinned file: its size, then its SHA-256."""
        try:
            if path.stat().st_size != member.size:
                return False
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(_CHUNK), b""):
                    digest.update(chunk)
        except OSError:
            return False
        return digest.hexdigest() == member.sha256
