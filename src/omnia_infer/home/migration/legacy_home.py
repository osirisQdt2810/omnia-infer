"""``LegacyHome``: reads a 0.3/0.4/0.5 home's ``config.toml`` and what it already fetched,
without changing anything (§2.9)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from omnia_infer.config import AppConfig

#: A llama-server build's own folder name: ``<tag>-<backend>`` (``managed/home.py``, 0.5).
_LLAMA_SERVER_NAMES = ("llama-server", "llama-server.exe")


class LegacyHome:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @property
    def config_file(self) -> Path:
        return self.root / "config.toml"

    def is_pre_06(self) -> bool:
        """Whether ``config.toml`` is a 0.3-0.5 ``init``-written one, not yet migrated.

        ``[selection]`` already there means 0.6 wrote it (or it was migrated already): never a
        match. ``[managed]`` (0.4+) is unmistakable. A bare 0.3 config has neither — only
        ``init`` ever pins a probe other than ``auto`` (its own docstring: "init never writes
        auto"), which is what tells it apart from a hand-written ``configs/*.toml`` that
        happens to sit at this exact path without ever being migrated.
        """
        if not self.config_file.is_file():
            return False
        text = self.config_file.read_text(encoding="utf-8")
        if "[selection]" in text:
            return False
        if "[managed]" in text:
            return True
        try:
            config = self.load()
        except Exception:  # noqa: BLE001 - an unreadable config is not this migration's problem
            return False
        return config.devices.probe != "auto" and bool(config.models)

    def load(self) -> "AppConfig":
        from omnia_infer.config import AppConfig

        return AppConfig.load(self.config_file, home=self.root)

    def llama_cpp_binary(self) -> Optional[Path]:
        """The llama-server build this home already fetched (``managed/home.py``'s own
        ``bin/llama.cpp/<tag>-<backend>/``), preferring a GPU-capable one when there is a
        choice (its folder name sorts after a CPU-only build's); None when there is none."""
        base = self.root / "bin" / "llama.cpp"
        if not base.is_dir():
            return None
        found = [build_dir / name for build_dir in sorted(base.iterdir())
                for name in _LLAMA_SERVER_NAMES if (build_dir / name).is_file()]
        return found[-1] if found else None

    @staticmethod
    def gateway_has_faster_whisper() -> bool:
        """Whether THIS process's own interpreter already has ``faster_whisper`` importable —
        0.5 installed it beside the gateway, via its ``[stt]`` extra (§2.9)."""
        return importlib.util.find_spec("faster_whisper") is not None

    def whisper_weights_present(self, model_cache: Path, model_id: str) -> bool:
        """Whether 0.5's own speech-model folder (``<model_cache>/whisper/<id>/`` — a 0.5
        ``[paths] model_cache`` override honoured, never assumed to be the default
        ``.model-cache/``) already has files in it — adopted in place, never moved (§2.9)."""
        folder = model_cache / "whisper" / model_id
        return folder.is_dir() and any(folder.iterdir())

    def cuda_libs_dir(self) -> Optional[Path]:
        """0.5's own cuBLAS folder (``managed/home.py``'s ``bin/cuda-libs/<tag>/``, ``tag`` a
        pinned cuBLAS version, e.g. ``cublas-12.8.4.1``) — the first one with files in it, the
        same way :meth:`llama_cpp_binary` picks a build; None where there is none (CUDA never
        ran here, or faster-whisper's GPU mode never did)."""
        base = self.root / "bin" / "cuda-libs"
        if not base.is_dir():
            return None
        return next((d for d in sorted(base.iterdir()) if d.is_dir() and any(d.iterdir())),
                   None)
