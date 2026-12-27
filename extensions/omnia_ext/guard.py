"""``VersionGuard``: a change inside an engine is made only on a version it was tested with; on any
other the engine serves as its makers wrote it.

    VersionGuard  ``of(extension, package)``; ``installed()``, ``allows(version)``

What was tested is each extension's own ``extension.toml`` (``[tested_with]``); ``omnia-infer deps
check`` fails while a lock pins something else.
"""

from __future__ import annotations

import sys
from importlib import metadata
from pathlib import Path
from typing import Callable

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 only
    import tomli as tomllib


class VersionGuard:
    def __init__(self, package: str, tested: frozenset[str],
                 version: Callable[[str], str] = metadata.version) -> None:
        self.package = package
        self.tested = tested
        self._version = version

    @classmethod
    def of(cls, extension: str, package: str) -> VersionGuard:
        """``package``'s guard, from ``omnia_ext/<extension>/extension.toml``."""
        listed = Path(__file__).resolve().parent / extension / "extension.toml"
        tested = tomllib.loads(listed.read_text(encoding="utf-8"))["tested_with"]
        return cls(package, frozenset(tested.get(package, ())))

    def installed(self) -> str:
        """The installed version; "" when the package is not installed."""
        try:
            return self._version(self.package)
        except metadata.PackageNotFoundError:
            return ""

    def allows(self, version: str) -> bool:
        """Whether ``version`` (a local suffix, ``+cu126``, aside) was tested."""
        return bool(version) and version.split("+", 1)[0] in self.tested
