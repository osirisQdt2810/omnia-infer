"""``VersionGuard``: a patch applies only for the vLLM versions it lists (§6.12: a patch at
plugin load, re-checked on every upgrade; never a source patch).

    VersionGuard  ``allows(version)``, ``installed()``
"""

from __future__ import annotations

from importlib import metadata
from typing import Callable


class VersionGuard:
    def __init__(self, supported: frozenset[str],
                 version: Callable[[str], str] = metadata.version) -> None:
        self.supported = supported
        self._version = version

    def installed(self) -> str:
        """The installed vLLM's version; "" when none is."""
        try:
            return self._version("vllm")
        except metadata.PackageNotFoundError:
            return ""

    def allows(self, version: str) -> bool:
        """Whether ``version`` (a local suffix, ``+cu126``, aside) is listed."""
        return bool(version) and version.split("+", 1)[0] in self.supported
