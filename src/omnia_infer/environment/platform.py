"""``Platform``: the axis builds are declared against — never a measured value."""

from __future__ import annotations

import dataclasses
from typing import ClassVar


@dataclasses.dataclass(frozen=True)
class PlatformPattern:
    """What a build's platform row matches: ``"*"`` in any field matches everything."""

    os: str = "*"            # "macos" | "windows" | "linux" | "*"
    arch: str = "*"           # "arm64" | "x86_64" | "*"
    accelerator: str = "*"    # "metal" | "cuda" | "rocm" | "vulkan" | "cpu" | "*"

    ANY: ClassVar["PlatformPattern"]

    def matches(self, platform: "Platform") -> bool:
        return (self._field(self.os, platform.os) and self._field(self.arch, platform.arch)
                and self._field(self.accelerator, platform.accelerator))

    @staticmethod
    def _field(pattern: str, value: str) -> bool:
        return pattern == "*" or pattern == value


PlatformPattern.ANY = PlatformPattern()


@dataclasses.dataclass(frozen=True)
class Platform:
    """This machine's OS, architecture and GPU family — what decides which BUILDS exist."""

    os: str
    arch: str
    accelerator: str

    def matches(self, pattern: PlatformPattern) -> bool:
        return pattern.matches(self)
