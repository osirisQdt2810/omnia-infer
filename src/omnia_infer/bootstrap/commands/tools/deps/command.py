"""``omnia-infer deps check|impact|show|generate``: the dependency manifest (D39), a repository
tool run from a checkout; the installed package never reads the manifest.

    deps check [--manifest P]                  one JSON line per finding; exit 1 on any
    deps impact <name> [--json]                what bumping <name> touches
    deps impact --changed-from <ref> [--json]  what the change since <ref> touches
    deps show <ref> [--field F]                one entry as JSON, or one field's value
    deps generate [--manifest P]               refresh each lock's sha256 and the pins modules

Without ``--manifest`` and no ``deploy/deps/manifest.toml`` under the working folder, every
action exits 2.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from omnia_infer.bootstrap.commands.subcommand import Command, Failure

if TYPE_CHECKING:
    from omnia_infer.bootstrap.commands.tools.deps.impact import Codebase, Impact
    from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest

#: What a manifest-only change runs besides its impacted tests.
ALWAYS = ("tests/architecture", "tests/contracts")


class DepsCommand(Command):
    name = "deps"
    help = "check, explain and regenerate the pins of deploy/deps/manifest.toml (a checkout's)"
    homed = False

    def configure(self, parser: argparse.ArgumentParser) -> None:
        manifest = argparse.ArgumentParser(add_help=False)
        manifest.add_argument("--manifest", help="the manifest (default: "
                                                 "deploy/deps/manifest.toml under this folder)")
        actions = parser.add_subparsers(dest="action", required=True)
        actions.add_parser("check", parents=[manifest],
                           help="check the locks and the generated modules against it")
        impact = actions.add_parser("impact", parents=[manifest],
                                    help="what bumping a pin touches")
        impact.add_argument("name", nargs="?", help="an entry id or ref, an engine, or a "
                                                    "package a lock roots")
        impact.add_argument("--changed-from", metavar="REF",
                            help="the change from this git ref to the working tree instead")
        impact.add_argument("--json", action="store_true", help="one JSON line")
        show = actions.add_parser("show", parents=[manifest], help="one entry")
        show.add_argument("ref", help="kind:id, or an id")
        show.add_argument("--field", help="print only this field's value")
        actions.add_parser("generate", parents=[manifest],
                           help="refresh each lock's sha256 and the generated modules")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest

        path = Path(args.manifest) if args.manifest else Path.cwd() / Manifest.DEFAULT_PATH
        if not path.is_file():
            return Failure(f"no manifest at {path}: deps runs from a checkout of omnia-infer "
                           "(or pass --manifest)", code="no_manifest", exit_code=2).report()
        root = path.resolve().parents[2]
        action = {"check": self._check, "impact": self._impact, "show": self._show,
                  "generate": self._generate}[args.action]
        return action(args, path, root)

    @staticmethod
    def codebase(root: Path) -> Codebase:
        """The repository at ``root`` as the manifest's references see it: this install's
        engines and catalog (the checkout's own, when it is installed in development mode)."""
        from omnia_infer.bootstrap.commands.tools.deps.impact import Codebase
        from omnia_infer.engines.registry import ENGINES
        from omnia_infer.library.catalog import ModelCatalog

        engines = {name: engine.__module__ for name, engine in ENGINES.items()}
        models = {model.id: tuple(dict.fromkeys(v.engine for v in model.variants))
                  for model in ModelCatalog().models()}
        return Codebase(root, engines, models, model_tests=("tests/library/catalog",))

    def _check(self, args: argparse.Namespace, path: Path, root: Path) -> int:
        from omnia_infer.bootstrap.commands.tools.deps.checks import DepsCheck
        from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest

        manifest = Manifest.read(path)
        findings = DepsCheck().run(manifest, self.codebase(root))
        for finding in findings:
            print(json.dumps({"event": "finding", "entry": finding.entry,
                              "message": finding.message}), flush=True)
        print(json.dumps({"event": "checked", "entries": len(manifest.entries()),
                          "findings": len(findings)}), flush=True)
        return 1 if findings else 0

    def _impact(self, args: argparse.Namespace, path: Path, root: Path) -> int:
        from omnia_infer.bootstrap.commands.tools.deps.impact import ImpactGraph
        from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest

        if bool(args.name) == bool(args.changed_from):
            return Failure.usage("deps impact takes a name or --changed-from, one of them"
                                 ).report()
        manifest = Manifest.read(path)
        graph = ImpactGraph(manifest, self.codebase(root))
        if args.name:
            impact = graph.of(args.name)
        else:
            before, changed = self._git_change(root, path, args.changed_from)
            impact = graph.changed(before, manifest, changed)
        self._say(impact, args.json)
        return 0

    @staticmethod
    def _git_change(root: Path, path: Path,
                    ref: str) -> tuple[Optional[Manifest], tuple[str, ...]]:
        """The manifest at ``ref`` (None when it had none) and the files changed since."""
        from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest

        rel = path.resolve().relative_to(root).as_posix()

        def git(*argv: str) -> subprocess.CompletedProcess:
            return subprocess.run(("git", *argv), cwd=root, capture_output=True, text=True)

        diff = git("diff", "--name-only", ref)
        if diff.returncode != 0:
            raise RuntimeError(f"git diff {ref}: {diff.stderr.strip()}")
        shown = git("show", f"{ref}:{rel}")
        before = Manifest.parse(shown.stdout, f"{ref}:{rel}") if shown.returncode == 0 else None
        return before, tuple(line for line in diff.stdout.splitlines() if line)

    @staticmethod
    def _say(impact: Impact, as_json: bool) -> None:
        paths = impact.pytest_paths(ALWAYS)
        if as_json:
            print(json.dumps({"event": "impact", **dataclasses.asdict(impact),
                              "pytest": list(paths) if paths is not None else None}),
                  flush=True)
            return
        for label, values in (("entries", impact.entries), ("engines", impact.engines),
                              ("models", impact.models), ("modules", impact.modules),
                              ("tests", impact.tests), ("ci jobs", impact.ci_jobs)):
            print(f"{label}: {', '.join(values) or '-'}")
        print("runs: the full suite" if paths is None else f"runs: pytest {' '.join(paths)}")

    def _show(self, args: argparse.Namespace, path: Path, root: Path) -> int:
        from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest

        entry = Manifest.read(path).entry(args.ref)
        fields = {"kind": entry.kind, "ref": entry.ref, **dataclasses.asdict(entry)}
        if args.field is None:
            print(json.dumps(fields), flush=True)
        elif args.field in fields:
            value = fields[args.field]
            print(value if isinstance(value, str) else json.dumps(value), flush=True)
        else:
            return Failure.usage(f"{entry.ref} has no field {args.field!r} (it has "
                                 f"{', '.join(sorted(fields))})").report()
        return 0

    def _generate(self, args: argparse.Namespace, path: Path, root: Path) -> int:
        from omnia_infer.bootstrap.commands.tools.deps.impact import Codebase
        from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest, lock_sha256_updated
        from omnia_infer.bootstrap.commands.tools.deps.render import PinsRenderer

        manifest = Manifest.read(path)
        # The root alone (only the lock files are read): the full codebase imports the catalog,
        # whose entries import the very modules this may have to restore.
        codebase = Codebase(root)
        shas = {row.id: row.digest(codebase.lock_file(row).read_bytes())
                for row in manifest.locks() if codebase.lock_file(row).is_file()}
        text = path.read_text(encoding="utf-8")
        updated = lock_sha256_updated(text, shas)
        if updated != text:
            path.write_text(updated, encoding="utf-8", newline="\n")
            manifest = Manifest.read(path)
        written = []
        for rel, rendered in PinsRenderer().render(manifest).items():
            target = root / rel
            if not target.is_file() or target.read_text(encoding="utf-8") != rendered:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(rendered, encoding="utf-8", newline="\n")
                written.append(rel)
        print(json.dumps({"event": "generated", "written": written,
                          "manifest_updated": updated != text}), flush=True)
        return 0
