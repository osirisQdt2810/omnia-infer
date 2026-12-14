"""``GoGatewayWorker``: the native gateway worker (``native/go/gateway-worker``, 1.1, D44).

What runs is the pinned build of this platform and this exact omnia-infer version, a member of
that platform's release kit (an ``[[artifact]]`` row in a ``[[bundle]]``; the generated
``GATEWAY_WORKER``), taken through ``BundleFetcher``: the kit fetched once into
``<home>/bin/native/<version>/``, the binary extracted and verified by size and SHA-256 before it
is used; the folder ``OMNIA_INFER_ARTIFACTS_DIR`` names is read first (the kit, or the binary
alone: an offline host). Its version must equal the supervisor's (the channel refuses any other
at ``Hello``), so the folder is keyed by version and an upgrade fetches the new one.
:meth:`GoGatewayWorker.prepare` raises ``ConfigError`` when it cannot be had (no build for this
platform or version, a fetch that fails, a file that is not the pinned one); the selector then
runs the Python workers.

Holds: ``GoGatewayWorker``.
"""

from __future__ import annotations

import stat
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Mapping, Optional

from omnia_infer.core.errors import ConfigError
from omnia_infer.server.bootstrap.gateway.implementations.base import GatewayWorker

if TYPE_CHECKING:
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.inference.engines.requirements import BundleMember
    from omnia_infer.inference.install.fetch.pinned import PinnedFetch


class GoGatewayWorker(GatewayWorker):
    """The native gateway worker of this platform and version."""

    implementation: ClassVar[str] = "go"
    #: The knob naming a folder of released files (an offline host).
    ARTIFACTS_ENV: ClassVar[str] = "OMNIA_INFER_ARTIFACTS_DIR"

    def __init__(self, home: "HomeLayout", version: str,
                 pins: Optional[Mapping[str, "BundleMember"]] = None,
                 fetcher: Optional["PinnedFetch"] = None, *,
                 platform: Optional[str] = None) -> None:
        """``pins``: the builds by platform (the generated ``GATEWAY_WORKER`` when None);
        ``fetcher``: how a kit is downloaded (the network's when None); ``platform``: this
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
        from omnia_infer.inference.install.fetch.bundle import BundleFetcher
        from omnia_infer.inference.install.fetch.pinned import FetchError

        member = self.artifact()
        try:
            target = BundleFetcher(self.home.bin_dir, self._fetcher).member(member)
        except FetchError as exc:
            raise ConfigError(f"the native gateway worker could not be had ({exc}); on a host "
                              f"with no network, put {member.bundle.name} (or {member.name}) "
                              f"in the folder {self.ARTIFACTS_ENV} names") from None
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return target

    def artifact(self) -> "BundleMember":
        """This platform's build, for this version.

        Raises:
            ConfigError: there is none.
        """
        pins = self._pins
        if pins is None:
            from omnia_infer.inference.engines.pins import GATEWAY_WORKER

            pins = GATEWAY_WORKER
        platform = self._platform or self.platform_key()
        member = pins.get(platform)
        if member is None:
            raise ConfigError(f"no native gateway worker is built for {platform} (only for "
                              f"{', '.join(sorted(pins)) or 'no platform'})")
        if member.version != self.version:
            raise ConfigError(f"the native gateway worker is pinned at {member.version}, "
                              f"this omnia-infer is {self.version}")
        return member

    @staticmethod
    def platform_key() -> str:
        """This machine as the manifest names a platform: ``<os>-<arch>``."""
        from omnia_infer.devices.machine.host import Host

        host = Host.current()
        return f"{host.system}-{host.arch}"
