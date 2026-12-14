"""``[nodes]`` and ``[gateway]``: the machines and the processes one server spans.

Holds: ``NodeSettings``, ``NodesStore``, ``GatewaySettings``, ``GatewayStore``.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import math
from pathlib import Path
from typing import Any, ClassVar, Mapping, Optional

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables.document import TomlTable


@dataclasses.dataclass(frozen=True)
class NodeSettings:
    """``[nodes]``: the listener other machines' agents dial, its certificate, the CA their data
    ports are checked against ("" for the system's), the slices they may offer (none named:
    this machine's own) and their lease."""

    host: str
    port: int
    tls_cert: str = ""
    tls_key: str = ""
    ca: str = ""
    slices: tuple[str, ...] = ()
    lease_seconds: float = 5.0

    @property
    def loopback(self) -> bool:
        return self.host == "localhost" or _is_loopback(self.host)


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class NodesStore:
    """``[nodes]`` in ``config.toml``: whether, and how, other machines' agents join."""

    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "nodes")

    def settings(self) -> Optional[NodeSettings]:
        """None when ``listen`` is absent or empty (no remote nodes).

        Raises:
            ConfigError: ``listen`` is not ``host:port``; a listener off loopback has no
                certificate and key; ``slices`` is not a list of names; ``lease_seconds`` is
                not a number above 1.
        """
        raw = self._table.read()
        listen = raw.get("listen", "")
        if not isinstance(listen, str):
            raise ConfigError(f"[nodes] listen must be a string, not {listen!r}")
        if not listen.strip():
            return None
        host, port = self._address(listen.strip())
        cert, key, ca = (self._text(raw, name) for name in ("tls_cert", "tls_key", "ca"))
        slices = raw.get("slices", [])
        if not isinstance(slices, list) or not all(isinstance(s, str) and s for s in slices):
            raise ConfigError(f"[nodes] slices must be a list of slice names, not {slices!r}")
        lease = raw.get("lease_seconds", 5.0)
        if isinstance(lease, bool) or not isinstance(lease, (int, float)) \
                or not math.isfinite(lease) or lease <= 1.0:
            raise ConfigError(f"[nodes] lease_seconds must be a number above 1, not {lease!r}")
        settings = NodeSettings(host, port, cert, key, ca, tuple(slices), float(lease))
        if not settings.loopback and not (cert and key):
            raise ConfigError(f"[nodes] listen = {listen!r} is off loopback: tls_cert and "
                              "tls_key are required")
        return settings

    @staticmethod
    def _address(listen: str) -> tuple[str, int]:
        host, sep, port = listen.rpartition(":")
        host = host[1:-1] if host.startswith("[") and host.endswith("]") else host
        if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
            raise ConfigError(f"[nodes] listen must be host:port, not {listen!r}")
        return host, int(port)

    @staticmethod
    def _text(raw: Mapping[str, Any], name: str) -> str:
        value = raw.get(name, "")
        if not isinstance(value, str):
            raise ConfigError(f"[nodes] {name} must be a path, not {value!r}")
        return value


@dataclasses.dataclass(frozen=True)
class GatewaySettings:
    """``[gateway]``: how many gateway worker processes serve the public socket (1: this one
    process, as on a desktop), and which worker they are."""

    workers: int = 1
    #: "python" (omnia-infer's own) or "go" (the pinned native worker, 1.1, D44).
    worker: str = "python"


class GatewayStore:
    """``[gateway]`` in ``config.toml``, read at ``serve``'s start (``serve --workers`` wins)."""

    MAX_WORKERS: ClassVar[int] = 32
    #: The workers ``[gateway] worker`` may name.
    WORKERS: ClassVar[tuple[str, ...]] = ("python", "go")

    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "gateway")

    def settings(self) -> GatewaySettings:
        """Raises ConfigError: ``workers`` is not a whole number from 1 to 32, or ``worker`` is
        neither ``"python"`` nor ``"go"``."""
        table = self._table.read()
        worker = table.get("worker", "python")
        if worker not in self.WORKERS or not isinstance(worker, str):
            raise ConfigError(f'[gateway] worker must be "python" or "go", not {worker!r}')
        return GatewaySettings(self.workers(table.get("workers", 1), "[gateway] workers"),
                               worker)

    @classmethod
    def workers(cls, value: Any, where: str) -> int:
        """``value`` as a worker count.

        Raises:
            ConfigError: it is not a whole number from 1 to :attr:`MAX_WORKERS`.
        """
        if isinstance(value, bool) or not isinstance(value, int) \
                or not 1 <= value <= cls.MAX_WORKERS:
            raise ConfigError(f"{where} must be a whole number from 1 to {cls.MAX_WORKERS}, "
                              f"not {value!r}")
        return value
