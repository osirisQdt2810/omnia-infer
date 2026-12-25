"""Environment-overridable knobs, read lazily (vLLM-style ``envs.NAME``).

Read a knob as ``envs.NAME`` (``from omnia_infer import envs; envs.OMNIA_INFER_KV_KEYS``). Each
read takes the *current* environment, so a test can ``monkeypatch.setenv`` at run time; an unset
or malformed value gives the knob's default and never raises.

These are small run-time switches, not the configuration: structured settings live in the
home's ``config.toml``. Where a knob overlaps a config field, the **env wins**, so a one-off
override needs no file edit. Add a knob as one entry of :data:`environment_variables`, keyed by
its variable's name, with a comment saying what it does and its values. Stdlib only: every layer
may import this module (``tests/architecture/test_layers.py``).
"""

from __future__ import annotations

import os
from typing import Any, Callable


def _str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value if value is not None else default


def _choice(name: str, choices: tuple[str, ...], default: str) -> str:
    """One of ``choices`` (case and surrounding spaces ignored); ``default`` when unset or not
    one of them (never raises)."""
    value = _str(name).strip().lower()
    return value if value in choices else default


environment_variables: dict[str, Callable[[], Any]] = {
    # ── KV keys and prefix index (D43) ── which implementation computes omnia's KV block keys,
    # holds each pool's prefix index and maps an agent's engine hashes: "rust" (the
    # omnia-infer-kv wheel), "python" (omnia-infer's own code, the oracle) or "auto" (the
    # default: rust when the wheel imports, else python). "rust" without the wheel says so in
    # the log and runs python.
    "OMNIA_INFER_KV_KEYS": lambda: _choice("OMNIA_INFER_KV_KEYS", ("auto", "python", "rust"),
                                           "auto"),
    # ── gateway workers (1.1, D44) ── which gateway worker a multi-process gateway ([gateway]
    # workers above 1) runs: "python" (omnia-infer's own) or "go" (the native worker). Wins over
    # [gateway] worker; "" (unset, or any other value) leaves it to the config. A native worker
    # that cannot be had here still falls back to the Python workers, with a warning.
    "OMNIA_INFER_GATEWAY_WORKER": lambda: _choice("OMNIA_INFER_GATEWAY_WORKER",
                                                  ("python", "go"), ""),
    # A folder holding released artifacts by file name, read before any download (an offline
    # host): the native gateway worker's binary and our own wheels (an engine's extension,
    # D41; also how an unreleased build is tried). "" (unset): download.
    "OMNIA_INFER_ARTIFACTS_DIR": lambda: _str("OMNIA_INFER_ARTIFACTS_DIR"),
    # ── sounds G2P (1.2, D46) ── where a phoneme model's reference phonemes come from: "espeak"
    # (espeak-ng, the alphabet the phoneme recogniser was trained on), "cmudict" (the CMU
    # Pronouncing Dictionary, pure Python, English only) or "auto" (the default: espeak when its
    # library loads, else cmudict, with one warning). Read when a phoneme model starts.
    "OMNIA_INFER_G2P": lambda: _choice("OMNIA_INFER_G2P", ("auto", "espeak", "cmudict"), "auto"),
    # ── live transcription (1.5, D50) ── which decoder a speech model's live transcription runs
    # (``WebSocket /v1/audio/stream``): "native" (the engine's own cache-aware streaming, e.g.
    # parakeet-mlx's), "redecode" (omnia-infer's own: the model's offline pass over the audio
    # so far, any engine) or "auto" (the default: native where the engine has one, else
    # redecode). "native" where there is none says so in the model's log and redecodes. Put on
    # the speech worker's command line as --streaming when a model starts.
    "OMNIA_INFER_STT_STREAMING": lambda: _choice("OMNIA_INFER_STT_STREAMING",
                                                 ("auto", "native", "redecode"), "auto"),
    # ── text recognition (1.6, D51) ── which reader an OCR model's worker reads pages with:
    # "native" (the platform's own: Apple's Vision framework on macOS), "model" (PP-OCRv6 on ONNX
    # Runtime, every platform) or "auto" (the default: native where it loads, else model).
    # "native" where there is none says so in the model's log and reads with the model. Put on
    # the worker's command line as --reader when a model starts.
    "OMNIA_INFER_OCR_READER": lambda: _choice("OMNIA_INFER_OCR_READER",
                                              ("auto", "native", "model"), "auto"),
    # ── voice activity (1.7, D52) ── which detector a voice-activity model's worker listens with:
    # "silero" (Silero VAD on ONNX Runtime, every platform) or "auto" (the default: the first
    # that runs on this machine). Put on the worker's command line as --detector when a model
    # starts.
    "OMNIA_INFER_VAD_DETECTOR": lambda: _choice("OMNIA_INFER_VAD_DETECTOR",
                                                ("auto", "silero"), "auto"),
}


def __getattr__(name: str) -> Any:
    # PEP 562: read at access time, not at import.
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return list(environment_variables)
