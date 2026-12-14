#!/usr/bin/env python3
"""Build our own wheels (``[[wheel]] origin = "ours"`` rows of ``deploy/deps/manifest.toml``:
``omnia-kernels`` and the engines' extensions, D41) reproducibly, and compare each with its row.

    python -m scripts.build.wheels                 # build all, compare; exit 1 on a mismatch
    python -m scripts.build.wheels --out dist/w    # keep the wheels (the release attaches them)
    python -m scripts.build.wheels --write         # set each row's size and sha256 to the build
    python -m scripts.build.wheels --source extensions/mlx --out d   # one source folder's only

Each wheel is built from its row's ``source`` with ``pip wheel --no-deps`` and a fixed
``SOURCE_DATE_EPOCH``; the build backend is pinned in each ``pyproject.toml`` (hatchling, whose
wheels are reproducible), so the same tree gives the same bytes on any machine. A change to a
wheel's sources therefore changes its sha256, and CI's ``Native`` job
(``extensions/kernels/ci.toml``) says so; the row's ``bundle`` names the release that first
ships the new bytes. Needs network (pip fetches the backend).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "deploy" / "deps" / "manifest.toml"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from omnia_infer.core.deps import Manifest  # noqa: E402
from omnia_infer.core.deps.manifest import WheelFile  # noqa: E402


class WheelBuilder:
    #: 2026-12-01T00:00:00Z: every file in every wheel carries this time.
    SOURCE_DATE_EPOCH = 1796083200

    def __init__(self, root: Path = ROOT, python: str = sys.executable) -> None:
        self._root = root
        self._python = python

    def rows(self, manifest: Manifest) -> list[WheelFile]:
        """Our wheels built here: not one installed through an extra (a compiled wheel that
        release.yml builds and publishes to PyPI on its own tag)."""
        return [row for row in manifest.of_kind(WheelFile)
                if row.origin == "ours" and not row.extras]

    def build(self, row: WheelFile, out: Path) -> Path:
        """``row``'s wheel, built into ``out``.

        Raises:
            RuntimeError: pip failed, or built a wheel of another name than the row's URL.
        """
        out.mkdir(parents=True, exist_ok=True)
        (out / row.filename).unlink(missing_ok=True)  # never compare a stale build
        env = {**os.environ, "SOURCE_DATE_EPOCH": str(self.SOURCE_DATE_EPOCH)}
        done = subprocess.run(
            [self._python, "-m", "pip", "wheel", "--no-deps", "--quiet", "--disable-pip-version-"
             "check", "-w", str(out), str(self._root / row.source)],
            env=env, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"{row.ref}: pip wheel failed:\n{done.stdout}{done.stderr}")
        built = out / row.filename
        if not built.is_file():
            names = ", ".join(sorted(p.name for p in out.glob("*.whl")))
            raise RuntimeError(f"{row.ref}: built {names}, not {row.filename} (its URL's name)")
        return built

    @staticmethod
    def compare(row: WheelFile, wheel: Path) -> Optional[dict]:
        """None when ``wheel`` is the row's bytes; else what differs."""
        data = wheel.read_bytes()
        sha256 = hashlib.sha256(data).hexdigest()
        if (len(data), sha256) == (row.size, row.sha256):
            return None
        return {"entry": row.ref, "size": len(data), "sha256": sha256,
                "manifest_size": row.size, "manifest_sha256": row.sha256}

    @staticmethod
    def updated(text: str, row_id: str, size: int, sha256: str) -> str:
        """``text`` (the manifest) with the ``[[wheel]]`` row ``row_id``'s size and sha256 set,
        every other byte kept (rows keep one key per line)."""
        out, in_row = [], False
        for line in text.splitlines(keepends=True):
            stripped = line.strip()
            if stripped.startswith("["):
                in_row = False
            elif re.fullmatch(rf'id\s*=\s*"{re.escape(row_id)}"', stripped):
                in_row = True
            elif in_row and stripped.startswith("size"):
                line = f"size = {size}\n"
            elif in_row and stripped.startswith("sha256"):
                line = f'sha256 = "{sha256}"\n'
            out.append(line)
        return "".join(out)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="keep the wheels in this folder")
    parser.add_argument("--write", action="store_true",
                        help="set each mismatched row's size and sha256 to the build's")
    parser.add_argument("--source", help="only the rows built from this folder (extensions/mlx)")
    args = parser.parse_args(argv)
    builder = WheelBuilder()
    manifest = Manifest.read(MANIFEST)
    mismatches = []
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(args.out) if args.out else Path(scratch)
        for row in builder.rows(manifest):
            if args.source and row.source.rstrip("/") != args.source.rstrip("/"):
                continue
            wheel = builder.build(row, out)
            found = builder.compare(row, wheel)
            print(json.dumps({"event": "built", "entry": row.ref, "wheel": wheel.name,
                              "matches": found is None}), flush=True)
            if found:
                mismatches.append(found)
                print(json.dumps({"event": "mismatch", **found}), flush=True)
    if mismatches and args.write:
        text = MANIFEST.read_text(encoding="utf-8")
        for found in mismatches:
            text = builder.updated(text, found["entry"].partition(":")[2], found["size"],
                                   found["sha256"])
        MANIFEST.write_text(text, encoding="utf-8", newline="\n")
        print(json.dumps({"event": "written", "rows": len(mismatches)}), flush=True)
        return 0
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
