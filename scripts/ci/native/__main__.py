"""``NativeCli``: the ``Native (<os>)`` job's three steps, and ``release.yml``'s.

    python -m scripts.ci.native affected --changed-from <base>
        The Test plan: the affected modules as a JSON list (``native-modules`` in
        ``$GITHUB_OUTPUT``); every module when git cannot say what changed.
    python -m scripts.ci.native toolchains --os <os> [--modules <json>]
        Which toolchains this OS's modules need (``any``, ``rust``, ``go`` and
        ``rust-workspaces`` in ``$GITHUB_OUTPUT``), so the job sets up only those.
    python -m scripts.ci.native run --os <os> [--modules <json>]
        Every selected module, each in its log group, then the summary; exit 1 if any failed.

``--modules`` empty or not JSON (a Test plan that could not be made) means every module.
``release-plan``, ``release-check`` and ``bundles`` are the release's (``release/commands.py``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from scripts.ci.native.catalog import ModuleCatalog
from scripts.ci.native.check.changes import GitChanges
from scripts.ci.native.check.runner import ModuleRunner
from scripts.ci.native.check.summary import RunSummary
from scripts.ci.native.descriptor import OSES
from scripts.ci.native.outputs import GithubOutput
from scripts.ci.native.release.commands import ReleaseCommands

ROOT = Path(__file__).resolve().parents[3]


class NativeCli:
    def __init__(self, root: Path = ROOT, runner: Optional[ModuleRunner] = None) -> None:
        self._root = root
        self._runner = runner

    def main(self, argv: Optional[Sequence[str]] = None) -> int:
        args = self._parser().parse_args(argv)
        catalog = ModuleCatalog.discover(self._root)
        if args.command == "affected":
            return self.affected(catalog, args.changed_from)
        release = ReleaseCommands(self._root, catalog)
        if args.command == "release-plan":
            return release.plan(args.tag)
        if args.command == "release-check":
            return release.check(args.tag, args.folder)
        if args.command == "bundles":
            return release.bundles(args.version, args.out)
        wanted = self.wanted(args.modules)
        if args.command == "toolchains":
            return self.toolchains(catalog, args.os, wanted)
        return self.run(catalog, args.os, wanted)

    def affected(self, catalog: ModuleCatalog, base: str) -> int:
        changed = GitChanges(self._root).since(base)
        if changed is None:
            print(f"git cannot say what changed since {base}: every module", file=sys.stderr)
        names = catalog.affected(changed)
        print(f"native modules: {', '.join(names) or 'none'}")
        GithubOutput.write({"native-modules": json.dumps(list(names))})
        return 0

    def toolchains(self, catalog: ModuleCatalog, os_name: str,
                   wanted: Optional[frozenset[str]]) -> int:
        modules = catalog.select(os_name, wanted)
        needed = catalog.toolchains(modules)
        rust = [module.name for module in modules if module.toolchain == "rust"]
        print(f"{os_name}: {', '.join(m.name for m in modules) or 'no module'}; "
              f"toolchains: {', '.join(sorted(needed)) or 'none'}")
        GithubOutput.write({"any": self._flag(modules), "rust": self._flag(rust),
                      "go": self._flag("go" in needed), "rust-workspaces": "\n".join(rust)})
        return 0

    def run(self, catalog: ModuleCatalog, os_name: str, wanted: Optional[frozenset[str]]) -> int:
        runner = self._runner or ModuleRunner(self._root, os_name)
        outcomes = [runner.run(module) for module in catalog.select(os_name, wanted)]
        summary = RunSummary(os_name, outcomes, catalog.skipped(os_name, wanted))
        print("\n".join(summary.lines()))
        step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if step_summary:
            summary.write(Path(step_summary))
        return 0 if summary.passed else 1

    @staticmethod
    def wanted(value: Optional[str]) -> Optional[frozenset[str]]:
        """The Test plan's module names; None (every module) when it gave none we can read."""
        try:
            names = json.loads(value) if value else None
        except json.JSONDecodeError:
            names = None
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            if value:
                print(f"unreadable module list {value!r}: every module", file=sys.stderr)
            return None
        return frozenset(names)

    @staticmethod
    def _flag(value: object) -> str:
        return "true" if value else "false"

    @staticmethod
    def _parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="python -m scripts.ci.native",
                                         description="The Native (<os>) CI job's driver.")
        commands = parser.add_subparsers(dest="command", required=True)
        affected = commands.add_parser("affected", help="the modules a change affects")
        affected.add_argument("--changed-from", required=True, metavar="REF")
        for name in ("toolchains", "run"):
            command = commands.add_parser(name)
            command.add_argument("--os", required=True, choices=OSES)
            command.add_argument("--modules", default="",
                                 help="the Test plan's JSON list (empty: every module)")
        plan = commands.add_parser("release-plan", help="what a tag releases")
        plan.add_argument("--tag", required=True)
        check = commands.add_parser("release-check", help="a module tag's files carry its version")
        check.add_argument("--tag", required=True)
        check.add_argument("folder", type=Path)
        bundles = commands.add_parser("bundles", help="build the release kits")
        bundles.add_argument("--version", required=True)
        bundles.add_argument("--out", required=True, type=Path)
        return parser


if __name__ == "__main__":
    sys.exit(NativeCli().main())
