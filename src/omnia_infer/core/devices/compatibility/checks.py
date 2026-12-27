"""``EnvCheck``: one condition a build's ``needs`` may require of this machine.

Holds: ``EnvCheck``, ``GlibcAtLeast``, ``CudaDriverAtLeast``, ``MacOsAtLeast``,
``PythonInRange``.
"""

from __future__ import annotations

import abc
import dataclasses
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from omnia_infer.core.devices.compatibility.environment import Environment


def _parsed(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split(".") if part.isdigit())


class EnvCheck(abc.ABC):
    """None when ``env`` satisfies it; else the reason it does not (shown in the ⓘ, §2.4)."""

    @abc.abstractmethod
    def check(self, env: "Environment") -> Optional[str]: ...


@dataclasses.dataclass(frozen=True)
class GlibcAtLeast(EnvCheck):
    minimum: str  # "2.38"

    def check(self, env: "Environment") -> Optional[str]:
        if env.glibc is None:  # not Linux, or it could not be read: nothing to say here
            return None
        if _parsed(env.glibc) < _parsed(self.minimum):
            return f"glibc {env.glibc} < {self.minimum}"
        return None


@dataclasses.dataclass(frozen=True)
class CudaDriverAtLeast(EnvCheck):
    minimum: str  # "12.4"

    def check(self, env: "Environment") -> Optional[str]:
        if env.cuda_driver is None:
            return None
        if _parsed(env.cuda_driver) < _parsed(self.minimum):
            return f"CUDA driver {env.cuda_driver} < {self.minimum}"
        return None


@dataclasses.dataclass(frozen=True)
class MacOsAtLeast(EnvCheck):
    """A build whose wheels need a newer macOS (vllm-metal's ``macosx_15_0``, D42)."""

    minimum: str  # "15.0"

    def check(self, env: "Environment") -> Optional[str]:
        if env.macos is None:  # not macOS, or it could not be read: nothing to say here
            return None
        if _parsed(env.macos) < _parsed(self.minimum):
            return f"macOS {env.macos} < {self.minimum}"
        return None


@dataclasses.dataclass(frozen=True)
class PythonInRange(EnvCheck):
    """Whether a standalone interpreter in this range can be provisioned here (ADR-051, moved
    server-side: ``library/install/env/python_provisioner.py``). Blocks only on a platform no
    standalone Python build targets at all — the provisioner, not the host's own interpreter, is
    what every engine env actually runs on."""

    minimum: tuple[int, int]
    maximum: Optional[tuple[int, int]] = None

    def check(self, env: "Environment") -> Optional[str]:
        if env.platform.os not in ("macos", "windows", "linux") or env.platform.arch not in (
                "arm64", "x86_64"):
            lo = ".".join(map(str, self.minimum))
            return f"no Python {lo}+ build is provisioned for {env.platform.os}/{env.platform.arch}"
        return None
