#!/usr/bin/env python3
"""Generate every engine's hashed pip lock, checked in under
``src/omnia_infer/inference/engines/locks/``, from the ``[[lock]]`` rows of
``deploy/deps/manifest.toml`` (D39).

    python -m scripts.deps.lock_engines              # every engine, every platform it is pinned for
    python -m scripts.deps.lock_engines kokoro        # one engine only
    python -m scripts.deps.lock_engines --check mlx   # regenerate into a temp folder, compare

Each lock is produced with ``uv pip compile --generate-hashes``, pinned to one Python version, one
``--python-platform`` and the row's ``--exclude-newer`` (what makes a regeneration reproduce the
file byte for byte), so the lock a machine gets at install time is exactly what was tested here —
never resolved fresh against whatever PyPI serves on the day someone installs. A missing lock
means the mode is unsupported (``LockSelector``); this script is the only place new ones are
written, so every engine's pins are regenerated the same way. After a regeneration,
``omnia-infer deps generate`` refreshes the rows' ``lock_sha256``.

Needs the manifest's ``uv`` (``omnia-infer deps show tool:uv --field version``) on PATH
(https://docs.astral.sh/uv/) and network access; it is a release-time tool, never run by the
gateway itself.
"""

from __future__ import annotations

import filecmp
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "omnia_infer"
LOCKS = PACKAGE / "inference" / "engines" / "locks"
MANIFEST = ROOT / "deploy" / "deps" / "manifest.toml"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from omnia_infer.bootstrap.commands.tools.deps.manifest import LockRow, Manifest  # noqa: E402


class Target(NamedTuple):
    os_name: str
    arch: str
    accelerator: str
    #: ``uv``'s own ``--python-platform`` spelling.
    uv_platform: str


_TARGETS = {
    "macos-arm64": Target("macos", "arm64", "cpu", "aarch64-apple-darwin"),
    "macos-arm64-metal": Target("macos", "arm64", "metal", "aarch64-apple-darwin"),
    "windows-x86_64": Target("windows", "x86_64", "cpu", "x86_64-pc-windows-msvc"),
    "windows-x86_64-cuda": Target("windows", "x86_64", "cuda", "x86_64-pc-windows-msvc"),
    "linux-x86_64": Target("linux", "x86_64", "cpu", "x86_64-manylinux_2_28"),
    "linux-x86_64-cuda": Target("linux", "x86_64", "cuda", "x86_64-manylinux_2_28"),
    "linux-x86_64-rocm": Target("linux", "x86_64", "rocm", "x86_64-manylinux_2_28"),
}


def _run(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    print("+ " + " ".join(args))
    return subprocess.run(args, check=True, **kwargs)


def compile_args(row: LockRow, dest: Path, overrides: Optional[Path] = None) -> list[str]:
    """The ``uv pip compile`` invocation that writes ``row``'s lock to ``dest``; ``overrides``
    is the file holding the row's ``overrides``, one per line (``lock_one`` writes it)."""
    target = _TARGETS[row.target]
    # The header names how to reproduce this file, never the machine that compiled it: without
    # --custom-compile-command, uv's own header embeds this invocation's absolute -o path — this
    # repo is public. The header is part of the file's bytes, so its text never changes.
    args = ["uv", "pip", "compile", "--generate-hashes", "--custom-compile-command",
            f"python -m scripts.deps.lock_engines {row.engine}", "--python-version", row.python,
            "--python-platform", target.uv_platform]
    if row.exclude_newer:
        args += ["--exclude-newer", row.exclude_newer]
    for package in row.no_emit:
        args += ["--no-emit-package", package]
    if overrides is not None:
        args += ["--override", str(overrides)]
    if row.extra_index:
        # Several packages (e.g. "packaging") exist on PyTorch's own index too, at a version
        # older than PyPI's; without this, uv's dependency-confusion guard picks the first
        # index's (stale) copy and refuses a dependency that needs the newer one.
        #
        # --emit-index-url writes the --extra-index-url into the lock file itself: without it,
        # the installer's pip -- restricted to the lock's own requirements file -- only sees
        # PyPI, where a "+cu126"/"+cpu" local version pinned here does not exist ("No matching
        # distribution found").
        args += ["--emit-index-url", "--extra-index-url", row.extra_index,
                 "--index-strategy", "unsafe-best-match"]
    return args + ["-o", str(dest), "-"]


def lock_one(row: LockRow, package: Path = PACKAGE) -> Path:
    """Compile ``row``'s lock to its path under ``package`` (the package, or a scratch copy of
    its layout); that path."""
    dest = package / row.lock_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    # uv's --python-platform names no macOS version: the deployment target is how a lock may
    # take wheels built for a newer macOS (vllm-metal's macosx_15_0).
    env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": row.macos_target} if row.macos_target \
        else None
    # The overrides file is named relative to a scratch working directory: uv writes the path
    # it was given into the lock ("# via --override ..."), which must not name this machine.
    with tempfile.TemporaryDirectory() as scratch:
        overrides = None
        if row.overrides:
            overrides = Path("overrides.txt")
            (Path(scratch) / overrides).write_text("\n".join(row.overrides) + "\n",
                                                   encoding="utf-8")
        _run(compile_args(row, dest.resolve(), overrides), input="\n".join(row.roots) + "\n",
             text=True, capture_output=True, env=env, cwd=scratch)
    print(f"  -> {dest}")
    return dest


def _rows(manifest: Manifest, engines: list[str]) -> list[LockRow]:
    known = sorted({row.engine for row in manifest.locks()})
    for engine in engines:
        if engine not in known:
            raise SystemExit(f"no [[lock]] row for {engine!r} (known: {', '.join(known)})")
    return [row for row in manifest.locks() if row.generated and
            (not engines or row.engine in engines)]


def main(argv: list[str]) -> int:
    check = "--check" in argv
    engines = [arg for arg in argv if arg != "--check"]
    rows = _rows(Manifest.read(MANIFEST), engines)
    if not check:
        for row in rows:
            lock_one(row)
        return 0
    differ = []
    with tempfile.TemporaryDirectory() as scratch:
        for row in rows:
            built = lock_one(row, Path(scratch))
            if not filecmp.cmp(built, PACKAGE / row.lock_path, shallow=False):
                differ.append(row.lock_path)
    for path in differ:
        print(f"DIFFERS: {path}", file=sys.stderr)
    print(f"{len(rows) - len(differ)} of {len(rows)} lock(s) reproduce byte for byte")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
