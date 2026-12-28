"""``PlatformBuild``: one engine's build for one mode and platform pattern — data, no ``if os==``.

``Engine.support()`` walks an engine's ``builds`` and turns the first match for ``(mode, this
platform)`` into an ``EngineSupport``; this module only describes a row of that table.

    PlatformBuild  one row: the mode, the platforms, what is installed there
    CUBLAS         (os, arch) -> cuBLAS, for the engines whose CUDA build does not bring it
"""

from __future__ import annotations

import dataclasses
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable, Mapping

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.checks import EnvCheck
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.builds.pins import GPU_LIBS
from omnia_infer.engines.builds.requirements import (
    GpuLibsRequirement,
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)

if TYPE_CHECKING:
    from omnia_infer.core.devices.compatibility.environment import Environment

#: cuBLAS 12.8, fetched once for every engine that needs it (§2.4 "Download economy").
CUBLAS: Mapping[tuple[str, str], GpuLibsRequirement] = MappingProxyType({
    ("linux", "x86_64"): GPU_LIBS["cublas-linux-x86_64"],
    ("windows", "x86_64"): GPU_LIBS["cublas-windows-x86_64"]})


@dataclasses.dataclass(frozen=True)
class PlatformBuild:
    mode: Mode
    #: The install plan this build needs on ``env`` (an engine's own factory function).
    plan: Callable[["Environment"], "InstallPlan"]
    pattern: PlatformPattern = PlatformPattern.ANY
    #: What this machine must satisfy for the build to run unwaived (``GlibcAtLeast("2.38")``).
    needs: tuple[EnvCheck, ...] = ()
    #: An operator binary name (``Environment.operator_binaries``) that, if set, waives ``needs``
    #: (a server built by hand need not meet the prebuilt one's glibc floor).
    overridable_by: str = ""
    #: False: the build exists but is not worth offering (too slow, §2.4).
    viable: bool = True

    @classmethod
    def locked(cls, mode: Mode, lock: str, *, accelerator: str = "cpu", download_mib: int = 0,
               pattern: PlatformPattern = PlatformPattern.ANY,
               python: tuple = ((3, 13), (3, 14)), needs: tuple[EnvCheck, ...] = (),
               gpu_libs: Mapping[tuple[str, str], GpuLibsRequirement] = MappingProxyType({}),
               viable: bool = True) -> "PlatformBuild":
        """The usual build: a venv of ``lock``'s pinned packages (the lock file for this machine
        and ``accelerator``), under the interpreter the lock was resolved for (never another: a
        gateway that runs on one is given the right one), and the ``gpu_libs`` of this machine
        (:data:`CUBLAS`), where it has any."""

        def plan(env: "Environment") -> InstallPlan:
            machine = (env.platform.os, env.platform.arch)
            packages = PipLockRequirement(lock, *machine, accelerator, download_mib=download_mib)
            libs = (gpu_libs[machine],) if machine in gpu_libs else ()
            return InstallPlan((PythonRequirement(*python), packages, *libs))

        return cls(mode, plan, pattern, needs, viable=viable)

    def matches(self, mode: Mode, platform) -> bool:
        return self.mode == mode and platform.matches(self.pattern)

    def shortfall(self, env: "Environment") -> str:
        """Why this build cannot run on ``env``, or "" when it can (waived or satisfied)."""
        if self.overridable_by and self.overridable_by in env.operator_binaries:
            return ""
        for check in self.needs:
            reason = check.check(env)
            if reason:
                return reason
        return ""
