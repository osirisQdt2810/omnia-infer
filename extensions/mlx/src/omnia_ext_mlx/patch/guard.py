"""``VersionGuard``: a patch applies only for the versions its package was tested with (the
manifest's ``tested_with``, generated into ``tested.py`` beside this module).

    VersionGuard  ``installed()``, ``allows(version)``
"""

from __future__ import annotations

from importlib import metadata
from typing import Callable, Optional

from omnia_ext_mlx.patch.tested import TESTED_WITH


class VersionGuard:
    def __init__(self, package: str, tested: Optional[frozenset[str]] = None,
                 version: Callable[[str], str] = metadata.version) -> None:
        self.package = package
        self.tested = TESTED_WITH.get(package, frozenset()) if tested is None else tested
        self._version = version

    def installed(self) -> str:
        """The installed version; "" when the package is not installed."""
        try:
            return self._version(self.package)
        except metadata.PackageNotFoundError:
            return ""

    def allows(self, version: str) -> bool:
        return bool(version) and version in self.tested
