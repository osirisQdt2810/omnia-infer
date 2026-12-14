"""``GoGatewayWorker``: the native gateway worker (``native/go/gateway-worker``, 1.1, D44).

What runs is the pinned build of this platform and this exact omnia-infer version (an
``[[artifact]]`` row; the generated ``GATEWAY_WORKER``), fetched once into
``<home>/bin/gateway-worker/<version>/`` and verified by size and SHA-256 before it is used,
read first from the folder ``OMNIA_INFER_ARTIFACTS_DIR`` names when that holds it (an offline
host). Its version must equal the supervisor's (the channel refuses any other at ``Hello``), so
the folder is keyed by version and an upgrade fetches the new one. :meth:`GoGatewayWorker.prepare`
raises ``ConfigError`` when it cannot be had (no build for this platform or version, a fetch
that fails, a file that is not the pinned one); the selector then runs the Python workers.

Holds: ``GoGatewayWorker``.
"""

from __future__ import annotations

import hashlib
import shutil
import stat
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Mapping, Optional

from omnia_infer import envs
from omnia_infer.core.errors import ConfigError
from omnia_infer.server.bootstrap.gateway.implementations.base import GatewayWorker

if TYPE_CHECKING:
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.inference.engines.requirements import PinnedArtifact
    from omnia_infer.inference.install.fetch.pinned import PinnedFetch


class GoGatewayWorker(GatewayWorker):
    """The native gateway worker of this platform and version."""

    implementation: ClassVar[str] = "go"
    #: The knob naming a folder of released artifacts (an offline host).
    ARTIFACTS_ENV: ClassVar[str] = "OMNIA_INFER_ARTIFACTS_DIR"
    #: Where the native worker is kept, under the home's ``bin/``.
    FOLDER: ClassVar[str] = "gateway-worker"

    def __init__(self, home: "HomeLayout", version: str,
                 pins: Optional[Mapping[str, "PinnedArtifact"]] = None,
                 fetcher: Optional["PinnedFetch"] = None, *,
                 platform: Optional[str] = None) -> None:
        """``pins``: the builds by platform (the generated ``GATEWAY_WORKER`` when None);
        ``fetcher``: how one is downloaded (the network's when None); ``platform``: this
        machine's ``<os>-<arch>`` (asked of the host when None)."""
        self.home = home
        self.version = version
        self._pins = pins
        self._fetcher = fetcher
        self._platform = platform
        self._path: Optional[Path] = None

    def prepare(self) -> None:
        """Fetch and verify the binary, once.

        Raises:
            ConfigError: it cannot be had here.
        """
        self._path = self.ensure()

    def executable(self) -> list[str]:
        """The binary (prepared first when it was not).

        Raises:
            ConfigError: it cannot be had here.
        """
        if self._path is None:
            self.prepare()
        assert self._path is not None
        return [str(self._path)]

    def ensure(self) -> Path:
        """The native worker for this platform and version, fetched and verified once.

        Raises:
            ConfigError: none is pinned for this platform or version, or it could not be had
                (offline, or not the pinned file).
        """
        artifact = self.artifact()
        target = self.home.bin_dir / self.FOLDER / self.version / artifact.name
        if self._verified(target, artifact):
            return target
        offline = envs.OMNIA_INFER_ARTIFACTS_DIR
        if offline and (Path(offline) / artifact.name).is_file():
            source = Path(offline) / artifact.name
            if not self._verified(source, artifact):
                raise ConfigError(f"{source} is not the pinned {artifact.name} (its size or "
                                  "SHA-256 differs)")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        else:
            self._fetch(artifact, target)
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return target

    def artifact(self) -> "PinnedArtifact":
        """This platform's build, for this version.

        Raises:
            ConfigError: there is none.
        """
        pins = self._pins
        if pins is None:
            from omnia_infer.inference.engines.pins import GATEWAY_WORKER

            pins = GATEWAY_WORKER
        platform = self._platform or self.platform_key()
        artifact = pins.get(platform)
        if artifact is None:
            raise ConfigError(f"no native gateway worker is built for {platform} (only for "
                              f"{', '.join(sorted(pins)) or 'no platform'})")
        if artifact.version != self.version:
            raise ConfigError(f"the native gateway worker is pinned at {artifact.version}, "
                              f"this omnia-infer is {self.version}")
        return artifact

    @staticmethod
    def platform_key() -> str:
        """This machine as the manifest names a platform: ``<os>-<arch>``."""
        from omnia_infer.devices.machine.host import Host

        host = Host.current()
        return f"{host.system}-{host.arch}"

    def _fetch(self, artifact: "PinnedArtifact", target: Path) -> None:
        from omnia_infer.inference.catalog import PinnedAsset
        from omnia_infer.inference.install.fetch.pinned import FetchError, PinnedFetch

        fetcher = self._fetcher or PinnedFetch()
        try:
            fetcher.fetch(PinnedAsset(artifact.url, artifact.size, artifact.sha256,
                                      artifact.name), target)
        except FetchError as exc:
            raise ConfigError(f"the native gateway worker could not be fetched from "
                              f"{artifact.url} ({exc}); on a host with no network, put "
                              f"{artifact.name} in the folder {self.ARTIFACTS_ENV} "
                              "names") from None

    @staticmethod
    def _verified(path: Path, artifact: "PinnedArtifact") -> bool:
        """Whether ``path`` is the pinned file: its size, then its SHA-256."""
        try:
            if path.stat().st_size != artifact.size:
                return False
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
        except OSError:
            return False
        return digest.hexdigest() == artifact.sha256
