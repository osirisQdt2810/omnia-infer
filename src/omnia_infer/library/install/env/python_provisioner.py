"""``PythonProvisioner``: a host Python in an engine's range, else a pinned standalone build.

ADR-051, moved server-side: kokoro needs Python ``>=3.10,<3.13`` while the gateway may run
3.13, so its env is built from whichever interpreter satisfies it — a host one if there is one,
else :class:`~omnia_infer.library.install.env.python_builds.StandalonePythonPins`'s own.

Holds: ``NoPythonAvailable``, ``PythonProvisioner``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from omnia_infer.library.install.env.python_builds import ARCHIVE_ROOT, StandalonePythonPins
from omnia_infer.library.install.fetch.archive import Archive
from omnia_infer.library.install.fetch.pinned import FetchProgress, PinnedFetch, no_progress

if TYPE_CHECKING:
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.engines.builds.requirements import PythonRequirement

#: Candidate host interpreter names, newest first (matched against ``PythonRequirement``).
_HOST_CANDIDATES = ("python3.13", "python3.12", "python3.11", "python3.10", "python3", "python")


class NoPythonAvailable(RuntimeError):
    """No host interpreter in range, and no standalone build is provisioned for this platform
    or satisfies the requirement."""


def _describe(requirement: "PythonRequirement") -> str:
    minimum = ".".join(map(str, requirement.minimum))
    if requirement.maximum is None:
        return f"{minimum}+"
    return f"{minimum}, below {'.'.join(map(str, requirement.maximum))}"


class PythonProvisioner:
    def __init__(self, pins: Optional[StandalonePythonPins] = None,
                fetch: Optional[PinnedFetch] = None,
                which: Callable[[str], Optional[str]] = shutil.which,
                run: Callable[..., Any] = subprocess.run) -> None:
        self._pins = pins or StandalonePythonPins()
        self._fetch = fetch or PinnedFetch()
        self._which = which
        self._run = run

    def provision(self, requirement: "PythonRequirement", env: "Environment", runtime_dir: Path,
                 *, progress: FetchProgress = no_progress) -> Path:
        """A Python executable satisfying ``requirement``: a host one if found, else the
        pinned standalone build, fetched and unpacked under ``runtime_dir`` on first need.

        Raises:
            NoPythonAvailable: no host interpreter is in range, and no pinned standalone build
                satisfies ``requirement`` either (never left to pip as an opaque exit code).
        """
        host = self._host_match(requirement)
        if host is not None:
            return host
        minor = self._pins.best_for(requirement)
        if minor is None:
            pins = ", ".join(".".join(map(str, m)) for m in self._pins.minor_versions())
            raise NoPythonAvailable(
                f"no Python {_describe(requirement)} is installed, and none of the pinned "
                f"standalone builds ({pins}) satisfies it")
        asset = self._pins.archive_for(minor, env.platform.os, env.platform.arch)
        if asset is None:
            raise NoPythonAvailable(
                f"no Python {_describe(requirement)} is installed, and no standalone build is "
                f"provisioned for {env.platform.os}/{env.platform.arch}")
        version_dir = runtime_dir / f"python-{self._pins.version_string(minor)}"
        binary = version_dir / ARCHIVE_ROOT / ("python.exe" if env.platform.os == "windows"
                                               else "bin/python3")
        if not binary.is_file():
            archive_path = runtime_dir / asset.name
            self._fetch.fetch(asset, archive_path, progress)
            Archive(archive_path).unpack(version_dir)
            archive_path.unlink(missing_ok=True)
        return binary

    def _host_match(self, requirement: "PythonRequirement") -> Optional[Path]:
        for name in _HOST_CANDIDATES:
            found = self._which(name)
            if found is None:
                continue
            version = self._version_of(found)
            if version is not None and requirement.satisfied_by(version):
                return Path(found)
        return None

    def _version_of(self, executable: str) -> Optional[tuple]:
        try:
            done = self._run([executable, "-c", "import sys; print(sys.version_info[0], "
                             "sys.version_info[1])"], capture_output=True, text=True,
                             timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if done.returncode != 0:
            return None
        try:
            major, minor = (int(part) for part in done.stdout.split())
        except ValueError:
            return None
        return major, minor


