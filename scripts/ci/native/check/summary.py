"""``RunSummary``: what the ``Native (<os>)`` job ran, one row a module, for the log and for
``$GITHUB_STEP_SUMMARY`` (the run's page)."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from scripts.ci.native.check.runner import Outcome


class RunSummary:
    def __init__(self, os_name: str, outcomes: Sequence[Outcome],
                 skipped: Mapping[str, str]) -> None:
        self._os = os_name
        self._outcomes = tuple(outcomes)
        self._skipped = dict(skipped)

    @property
    def passed(self) -> bool:
        return all(outcome.passed for outcome in self._outcomes)

    def lines(self) -> list[str]:
        """One plain line a module, for the log."""
        lines = [f"{o.name}: {'passed' if o.passed else 'FAILED at ' + str(o.failed_stage)} "
                 f"({o.seconds:.0f} s)" for o in self._outcomes]
        lines += [f"{name}: skipped ({why})" for name, why in sorted(self._skipped.items())]
        return lines or ["no native module"]

    def markdown(self) -> str:
        rows = [f"### Native ({self._os})", "", "| Module | Result | Time |", "| --- | --- | --- |"]
        for o in self._outcomes:
            # The first line, its pipes escaped: a table cell ends at a bare `|`.
            command = next(iter((o.failed_command or "").splitlines()), "").replace("|", "\\|")
            result = "pass" if o.passed else f"**FAIL** at {o.failed_stage}: `{command}`"
            rows.append(f"| `{o.name}` | {result} | {o.seconds:.0f} s |")
        rows += [f"| `{name}` | skipped ({why}) | |" for name, why in sorted(self._skipped.items())]
        return "\n".join(rows) + "\n"

    def write(self, path: Path) -> None:
        """Append the table to ``path`` (``$GITHUB_STEP_SUMMARY``)."""
        with path.open("a", encoding="utf-8") as summary:
            summary.write(self.markdown())
