"""``VietTtsWorker``: open Vietnamese TTS (``dangvansam/viet-tts``, installed from GitHub).

In 0.5, viet-tts ran as ITS OWN server (``viettts server``, started by Omnia's
``NativeRuntimeManager`` and spoken to as an OpenAI-compatible endpoint) rather than through a
worker Omnia wrote. Serving it through the common :class:`~omnia_infer.workers.common.
WorkerServer` instead needs the package's in-process synthesis call, which is not pinned by any
byte-for-byte source in this repository (§7: unverifiable without the real package installed).
This worker makes the best-effort call documented by the project's own README and surfaces any
mismatch as a clear ``engine_error`` rather than a crash — confirm the exact call on a real
machine before this ships (noted in the PR as a release-blocking follow-up, not a silent gap).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class RequestError(ValueError):
    """A request this worker refuses (unknown voice, nothing to speak)."""


class VietTtsWorker:
    """One viet-tts model, loaded once; ``speak`` returns raw 16-bit PCM samples."""

    #: viet-tts' own default sample rate (24 kHz); verify against the installed package.
    sample_rate = 24000

    def __init__(self, model_dir: str) -> None:
        self.model_dir = Path(model_dir)
        self._tts: Any = None

    @property
    def loaded(self) -> bool:
        return self._tts is not None

    def load(self) -> None:
        try:
            from viettts.tts import TTS
        except ImportError as exc:
            raise RequestError(f"the viettts package is not importable: {exc}") from exc
        self._tts = TTS(model_dir=str(self.model_dir)) if self.model_dir.is_dir() else TTS()

    def speak(self, text: str, voice: str, *, speed: float = 1.0) -> bytes:
        if not text.strip():
            raise RequestError("nothing to speak in this text")
        try:
            import numpy as np

            samples = self._tts.tts(text, voice=voice, speed=speed)
            array = np.asarray(samples, dtype=np.float32).reshape(-1)
            return bytes((np.clip(array, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
        except Exception as exc:  # noqa: BLE001 - a package-version mismatch, said plainly
            raise RequestError(f"viet-tts synthesis failed: {type(exc).__name__}: {exc}") from exc
