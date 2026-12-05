"""Running a fetch for a managed home, reported as JSON lines on stdout."""

from __future__ import annotations

from typing import Any, Callable, Optional

from omnia_infer.cli.failure import Failure
from omnia_infer.config import resolve_home


class FetchReport:
    """Runs one fetch, its progress and its end as JSON lines; a failure is a JSON ``error`` line
    and exit code 1."""

    @staticmethod
    def installer(home: Optional[str]):
        """The installer for the home ``--home`` names, on this machine."""
        from omnia_infer.managed import Installer, ManagedHome

        return Installer.here(ManagedHome(resolve_home(home)))

    def run(self, fetch: Callable[[Callable[[str], Any]], Any]) -> int:
        """Run ``fetch(progress)``; its ``ready`` line names the path it fetched to."""
        from omnia_infer.managed import EngineUnusable, FetchError, JsonLines, UnsafeArchive

        lines = JsonLines()
        try:
            path = fetch(lines.downloading)
        except (FetchError, EngineUnusable, UnsafeArchive, KeyError, OSError) as exc:
            return Failure.of(exc).report()
        lines.emit("ready", path=str(path))
        return 0
