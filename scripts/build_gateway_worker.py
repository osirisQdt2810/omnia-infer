#!/usr/bin/env python3
"""Build the native gateway worker (``native/go/gateway-worker``, D44) reproducibly, and keep the
``[[artifact]]`` rows of ``deploy/deps/manifest.toml`` true to the bytes.

    python scripts/build_gateway_worker.py --print 1.1.0        # the rows' size and sha256 lines
    python scripts/build_gateway_worker.py --check              # rebuild each row, compare
    python scripts/build_gateway_worker.py --out dist/          # the release's files (checked)

Each build is ``CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags "-buildid=
-X main.Version=<v>"`` (no commit stamped in, so a rebuild at the tag gives the same bytes) for
the row's platform, with the manifest's ``[[tool]] go`` (``omnia-infer deps show tool:go
--field version``): the same bytes on every host, so CI rebuilds every row on Linux and the
release workflow refuses to publish a binary whose sha256 is not its row's.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "native/go/gateway-worker"
MANIFEST = ROOT / "deploy" / "deps" / "manifest.toml"
RELEASES = "https://github.com/osirisQdt2810/omnia-infer/releases/download"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from omnia_infer.core.deps import Manifest  # noqa: E402
from omnia_infer.core.deps.manifest import ArtifactFile, ToolRow  # noqa: E402


class Target(NamedTuple):
    """A manifest platform as Go names it."""

    goos: str
    goarch: str

    @property
    def suffix(self) -> str:
        return ".exe" if self.goos == "windows" else ""


#: The platforms a gateway worker is built for, by the manifest's spelling.
TARGETS = {"macos-arm64": Target("darwin", "arm64"), "linux-x86_64": Target("linux", "amd64"),
           "windows-x86_64": Target("windows", "amd64")}


class GatewayWorkerBuild:
    """Builds the worker for one platform and version with the pinned Go."""

    def __init__(self, manifest: Manifest) -> None:
        self.manifest = manifest
        tool = manifest.entry("tool:go")
        assert isinstance(tool, ToolRow)
        self.go_version = tool.version

    def check_toolchain(self) -> None:
        """Raises SystemExit: the go on PATH is not the pinned one."""
        said = subprocess.run(["go", "env", "GOVERSION"], capture_output=True, text=True,
                              check=True).stdout.strip()
        if said != f"go{self.go_version}":
            raise SystemExit(f"go {said} is on PATH; the manifest pins go{self.go_version} "
                             "(a binary's sha256 holds only for that toolchain)")

    @staticmethod
    def name(version: str, platform: str) -> str:
        target = TARGETS[platform]
        return f"gateway-worker-{version}-{target.goos}-{target.goarch}{target.suffix}"

    def build(self, version: str, platform: str, out: Path) -> Path:
        """The worker for ``platform`` at ``version``, written to ``out`` (a folder)."""
        target = TARGETS[platform]
        path = out / self.name(version, platform)
        env = {**os.environ, "CGO_ENABLED": "0", "GOOS": target.goos, "GOARCH": target.goarch}
        subprocess.run(["go", "build", "-trimpath", "-buildvcs=false", "-ldflags",
                        f"-buildid= -X main.Version={version}", "-o", str(path), "."],
                       cwd=ROOT / SOURCE, env=env, check=True)
        return path

    def rows(self) -> list[ArtifactFile]:
        return [row for row in self.manifest.of_kind(ArtifactFile) if row.source == SOURCE]


def _digest(path: Path) -> tuple[int, str]:
    data = path.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="build_gateway_worker")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--print", metavar="VERSION", dest="version",
                        help="build every platform at VERSION and print its rows")
    action.add_argument("--check", action="store_true",
                        help="rebuild every [[artifact]] row and compare its size and sha256")
    action.add_argument("--out", type=Path, help="build every row into this folder (checked)")
    args = parser.parse_args(argv)
    build = GatewayWorkerBuild(Manifest.read(MANIFEST))
    build.check_toolchain()
    if args.version:
        with tempfile.TemporaryDirectory() as scratch:
            for platform in TARGETS:
                path = build.build(args.version, platform, Path(scratch))
                size, sha = _digest(path)
                print(f'[[artifact]]\nid = "{path.name.removesuffix(".exe")}"\n'
                      f'url = "{RELEASES}/v{args.version}/{path.name}"\nsize = {size}\n'
                      f'sha256 = "{sha}"\nsource = "{SOURCE}"\nversion = "{args.version}"\n'
                      f'platforms = ["{platform}"]\n')
        return 0
    rows = build.rows()
    if not rows:
        raise SystemExit(f"the manifest has no [[artifact]] built from {SOURCE}")
    failed = 0
    with tempfile.TemporaryDirectory() as scratch:
        out = args.out or Path(scratch)
        out.mkdir(parents=True, exist_ok=True)
        for row in rows:
            path = build.build(row.version, row.platforms[0], out)
            size, sha = _digest(path)
            if (size, sha) != (row.size, row.sha256) or not row.url.endswith("/" + path.name):
                print(f"{row.ref}: built {path.name} is {size} bytes, sha256 {sha}; the "
                      f"manifest pins {row.size} bytes, {row.sha256} at {row.url}")
                failed += 1
                if args.out:
                    path.unlink()
            else:
                print(f"{row.ref}: {path.name} matches ({size} bytes)")
    if failed and args.out:
        shutil.rmtree(args.out, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
