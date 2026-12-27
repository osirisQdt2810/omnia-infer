"""``PlatformBuild``: one engine's build for one mode and platform pattern — data, no ``if os==``.

``Engine.support()`` (generic, in ``engine.py``) walks an engine's ``builds`` and turns the
first match for ``(mode, this platform)`` into an :class:`~.engine_support.EngineSupport`; this
module only describes a row of that table.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Callable

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.checks import EnvCheck
from omnia_infer.core.devices.compatibility.environment import PlatformPattern

if TYPE_CHECKING:
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.engines.builds.requirements import InstallPlan


@dataclasses.dataclass(frozen=True)
class PlatformBuild:
    mode: Mode
    #: The install plan this build needs on ``env`` (an engine's own factory function).
    plan: Callable[["Environment"], "InstallPlan"]
    pattern: PlatformPattern = PlatformPattern.ANY
    #: What this machine must satisfy for the build to run unwaived (``GlibcAtLeast("2.38")``).
    needs: tuple[EnvCheck, ...] = ()
    #: An operator binary name (``Environment.operator_binaries``) that, if set, waives ``needs``
    #: (``"llamacpp"``: a hand-built ``llama-server`` need not meet the prebuilt's glibc floor).
    overridable_by: str = ""
    #: False: the build exists but is not worth offering (too slow, §2.4).
    viable: bool = True

    @classmethod
    def locked(cls, mode: Mode, lock: str, *, accelerator: str = "cpu", download_mib: int = 0,
               pattern: PlatformPattern = PlatformPattern.ANY,
               python: tuple = ((3, 13), (3, 14)), needs: tuple[EnvCheck, ...] = (),
               viable: bool = True) -> "PlatformBuild":
        """The usual build: a venv of ``lock``'s pinned packages (the lock file for this machine
        and ``accelerator``), under the interpreter the lock was resolved for."""
        from omnia_infer.engines.builds.requirements import (
            InstallPlan,
            PipLockRequirement,
            PythonRequirement,
        )

        def plan(env: "Environment") -> InstallPlan:
            return InstallPlan((PythonRequirement(*python), PipLockRequirement(
                lock, env.platform.os, env.platform.arch, accelerator,
                download_mib=download_mib)))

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
