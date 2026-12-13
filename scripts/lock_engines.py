#!/usr/bin/env python3
"""Generate every engine's hashed pip lock, checked in under
``src/omnia_infer/inference/engines/locks/``.

    python scripts/lock_engines.py              # every engine, every platform it is pinned for
    python scripts/lock_engines.py kokoro        # one engine only

Each lock is produced with ``uv pip compile --generate-hashes``, pinned to one Python version and
one ``--python-platform``, so the lock a machine gets at install time is exactly what was tested
here — never resolved fresh against whatever PyPI serves on the day someone installs. A missing
lock means the mode is unsupported (``LockSelector``); this script is the only place new ones are
added, so every engine's pins are regenerated the same way.

Needs ``uv`` on PATH (https://docs.astral.sh/uv/) and network access; it is a release-time tool,
never run by the gateway itself.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
LOCKS = ROOT / "src" / "omnia_infer" / "inference" / "engines" / "locks"

#: The CUDA wheel index the reference deployment's driver takes (see ``scripts/install.sh``'s
#: own comment on the vLLM/torch/CUDA combination this pins).
_CUDA_INDEX = "https://download.pytorch.org/whl/cu126"
_CPU_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
_TORCH_CUDA_PIN = "torch==2.9.1"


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


class EngineLocks(NamedTuple):
    #: Each row: target key, Python version, requirements (one per line), extra index (or None).
    rows: tuple[tuple[str, str, tuple[str, ...], str | None], ...]


_PY312 = "3.12"  # kokoro's own ceiling (< 3.13)
_PY313 = "3.13"

MANIFEST: dict[str, EngineLocks] = {
    "faster_whisper": EngineLocks((
        ("macos-arm64", _PY313, ("faster-whisper>=1.1,<2", "ctranslate2>=4.7,<5", "av"), None),
        ("windows-x86_64", _PY313, ("faster-whisper>=1.1,<2", "ctranslate2>=4.7,<5", "av"), None),
        ("linux-x86_64", _PY313, ("faster-whisper>=1.1,<2", "ctranslate2>=4.7,<5", "av"), None),
        ("windows-x86_64-cuda", _PY313,
        ("faster-whisper>=1.1,<2", "ctranslate2>=4.7,<5", "av"), None),
        ("linux-x86_64-cuda", _PY313,
        ("faster-whisper>=1.1,<2", "ctranslate2>=4.7,<5", "av"), None),
    )),
    "piper": EngineLocks((
        ("macos-arm64", _PY313, ("piper-tts", "onnxruntime"), None),
        ("windows-x86_64", _PY313, ("piper-tts", "onnxruntime"), None),
        ("linux-x86_64", _PY313, ("piper-tts", "onnxruntime"), None),
    )),
    "sentence_onnx": EngineLocks((
        ("macos-arm64", _PY313, ("onnxruntime", "tokenizers", "numpy"), None),
        ("windows-x86_64", _PY313, ("onnxruntime", "tokenizers", "numpy"), None),
        ("linux-x86_64", _PY313, ("onnxruntime", "tokenizers", "numpy"), None),
    )),
    "mlx": EngineLocks((
        # Unconstrained: the resolver picks the newest mlx-lm whose own mlx pin has a wheel for
        # this platform/Python (an explicit floor such as ">=0.31" can pick a yanked release
        # with no matching wheel at all, which --generate-hashes then refuses outright).
        ("macos-arm64-metal", _PY313, ("mlx-lm",), None),
    )),
    "mlx_whisper": EngineLocks((
        ("macos-arm64-metal", _PY313, ("mlx-whisper", "av"), None),
    )),
    "vllm": EngineLocks((
        ("linux-x86_64-cuda", _PY312, (_TORCH_CUDA_PIN, "vllm==0.16.0"), _CUDA_INDEX),
    )),
    "kokoro": EngineLocks((
        ("macos-arm64", _PY312, ("torch", "kokoro", "misaki[en]", "espeakng-loader"), None),
        ("windows-x86_64", _PY312,
        ("torch", "kokoro", "misaki[en]", "espeakng-loader"), _CPU_TORCH_INDEX),
        ("linux-x86_64", _PY312,
        ("torch", "kokoro", "misaki[en]", "espeakng-loader"), _CPU_TORCH_INDEX),
        ("macos-arm64-metal", _PY312, ("torch", "kokoro", "misaki[en]", "espeakng-loader"),
        None),
        ("windows-x86_64-cuda", _PY312,
        (_TORCH_CUDA_PIN, "kokoro", "misaki[en]", "espeakng-loader"), _CUDA_INDEX),
        ("linux-x86_64-cuda", _PY312,
        (_TORCH_CUDA_PIN, "kokoro", "misaki[en]", "espeakng-loader"), _CUDA_INDEX),
    )),
    "diffusers": EngineLocks((
        ("linux-x86_64-cuda", _PY313,
        (_TORCH_CUDA_PIN, "diffusers==0.35.1", "transformers==4.57.*", "huggingface-hub==0.36.*",
         "accelerate", "safetensors", "pillow"), _CUDA_INDEX),
        ("windows-x86_64-cuda", _PY313,
        (_TORCH_CUDA_PIN, "diffusers==0.35.1", "transformers==4.57.*", "huggingface-hub==0.36.*",
         "accelerate", "safetensors", "pillow"), _CUDA_INDEX),
        ("macos-arm64-metal", _PY313,
        ("torch", "diffusers==0.35.1", "transformers==4.57.*", "huggingface-hub==0.36.*",
         "accelerate", "safetensors", "pillow"), None),
    )),
    # viet-tts (git+https://github.com/dangvansam/viet-tts.git) is a VCS install: it has no
    # single resolvable version/hash pip-compile can lock the way a PyPI release can (§7). Its
    # lock is written by hand, pinned to its own commit, and carries no --require-hashes; the
    # engine env falls back to `--no-deps` alone for this one case (noted in EnvBuilder's
    # docstring, not hidden in this script).
}


#: Packages a lock leaves out (``--no-emit-package``): a dependency the engine's code never
#: imports at run time. mlx-whisper names torch only for its weight converter, never on the
#: transcription path (0.20); the rest are torch's own, needed by nothing else in that lock.
NO_EMIT: dict[str, tuple[str, ...]] = {
    "mlx_whisper": ("torch", "jinja2", "markupsafe", "networkx", "sympy", "mpmath",
                    "setuptools"),
}


def _run(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    print("+ " + " ".join(args))
    return subprocess.run(args, check=True, **kwargs)


def lock_one(engine: str, key: str, python_version: str, requirements: tuple[str, ...],
            extra_index: str | None) -> None:
    target = _TARGETS[key]
    dest = LOCKS / engine / f"{target.os_name}-{target.arch}-{target.accelerator}.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    # The header names how to reproduce this file, never the machine that compiled it: without
    # --custom-compile-command, uv's own header embeds this invocation's absolute -o path — this
    # repo is public.
    args = ["uv", "pip", "compile", "--generate-hashes", "--custom-compile-command",
           f"python scripts/lock_engines.py {engine}", "--python-version", python_version,
           "--python-platform", target.uv_platform, "-o", str(dest), "-"]
    for package in NO_EMIT.get(engine, ()):
        args[-3:-3] = ["--no-emit-package", package]
    if extra_index:
        # Several packages (e.g. "packaging") exist on PyTorch's own index too, at a version
        # older than PyPI's; without this, uv's dependency-confusion guard picks the first
        # index's (stale) copy and refuses a dependency that needs the newer one.
        #
        # --emit-index-url writes the --extra-index-url into the lock file itself: without it,
        # the installer's pip -- restricted to the lock's own requirements file -- only sees
        # PyPI, where a "+cu126"/"+cpu" local version pinned here does not exist ("No matching
        # distribution found").
        args[4:4] = ["--emit-index-url", "--extra-index-url", extra_index,
                     "--index-strategy", "unsafe-best-match"]
    _run(args, input="\n".join(requirements) + "\n", text=True, capture_output=True)
    print(f"  -> {dest.relative_to(ROOT)}")


def main(argv: list[str]) -> int:
    wanted = argv or sorted(MANIFEST)
    for engine in wanted:
        locks = MANIFEST.get(engine)
        if locks is None:
            print(f"no manifest entry for {engine!r} (known: {', '.join(sorted(MANIFEST))})",
                 file=sys.stderr)
            return 1
        for key, python_version, requirements, extra_index in locks.rows:
            lock_one(engine, key, python_version, requirements, extra_index)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
