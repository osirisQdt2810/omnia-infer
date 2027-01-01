"""``ReleaseCommands``: ``release.yml``'s steps, behind ``python -m scripts.ci.native``.

    release-plan --tag <tag>            which builds the tag needs (``$GITHUB_OUTPUT``)
    release-check --tag <tag> <folder>  a module tag's files all carry its version
    bundles --version <v> --out <dir>   the kits: every module's ``[release] bundle`` commands
                                        (on Linux, into one folder), omnia-infer's wheel, then
                                        one zip per ``[[bundle]]`` row and ``SHA256SUMS``
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.ci.native.catalog import ModuleCatalog
from scripts.ci.native.check.runner import ModuleRunner
from scripts.ci.native.descriptor import Command
from scripts.ci.native.outputs import GithubOutput
from scripts.ci.native.release.plan import ReleaseError, ReleasePlan, ReleaseTag


class ReleaseCommands:
    MANIFEST = "deploy/deps/manifest.toml"

    def __init__(self, root: Path, catalog: ModuleCatalog) -> None:
        self._root = root
        self._catalog = catalog

    def plan(self, tag: str) -> int:
        try:
            plan = ReleasePlan(self._catalog, ReleaseTag.parse(tag),
                               ReleasePlan.package_version(self._root))
        except ReleaseError as error:
            print(f"::error title=release::{error}")
            return 1
        print(f"{tag}: PyPI {', '.join(m.name for m in plan.pypi) or 'nothing'}; GitHub "
              f"{', '.join(m.name for m in plan.github) or 'nothing'}; kits from "
              f"{', '.join(m.name for m in plan.bundled) or 'nothing'}")
        GithubOutput.write(plan.outputs())
        return 0

    def check(self, tag: str, folder: Path) -> int:
        plan = ReleasePlan(self._catalog, ReleaseTag.parse(tag))
        misnamed = plan.misnamed(sorted(folder.iterdir()))
        for name in misnamed:
            print(f"::error title=release::{name} does not carry {tag}'s version")
        return 1 if misnamed else 0

    def bundles(self, version: str, out: Path, runner: ModuleRunner | None = None) -> int:
        runner = runner or ModuleRunner(self._root, "ubuntu")
        with tempfile.TemporaryDirectory() as scratch:
            built = Path(scratch) / "members"
            built.mkdir()
            for module in ReleasePlan.bundled_modules(self._catalog):
                stage = ("bundle", tuple(Command(run) for run in module.release.bundle))
                outcome = runner.run(module, [stage], {"OMNIA_CI_DIST": built.as_posix()})
                if not outcome.passed:
                    return 1
            wheel = self._package_wheel(Path(scratch) / "package")
            from scripts.build.bundle import KitBuilder, KitError

            try:
                kits = KitBuilder(self._manifest(), built).build(version, wheel, out)
            except KitError as error:
                print(f"::error title=bundles::{error}")
                return 1
        for kit in kits:
            print(f"{kit.name}: {kit.stat().st_size} bytes")
        return 0

    def _package_wheel(self, folder: Path) -> Path:
        """omnia-infer's own wheel, built from this checkout."""
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--quiet", "-w",
                        str(folder), str(self._root)], check=True)
        (wheel,) = folder.glob("omnia_infer-*.whl")
        return wheel

    def _manifest(self):
        source = str(self._root / "src")
        if source not in sys.path:
            sys.path.insert(0, source)
        from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest

        return Manifest.read(self._root / self.MANIFEST)
