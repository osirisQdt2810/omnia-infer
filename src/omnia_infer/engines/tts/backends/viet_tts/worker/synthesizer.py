"""``VietTtsSynthesizer``: one viet-tts model."""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_infer.engines.tts.backends.viet_tts.options import VietTtsOptions
from omnia_infer.engines.tts.worker.base import Synthesizer
from omnia_infer.engines.worker.server import RequestError


class VietTtsSynthesizer(Synthesizer):
    """One viet-tts model, loaded once; ``speak`` returns raw 16-bit PCM samples.

    Serving viet-tts through the common routes needs the package's in-process synthesis
    call, which is not pinned by any byte-for-byte source in this repository (§7): this makes
    the best-effort call the project's own README documents and surfaces any mismatch as a clear
    ``engine_error`` rather than a crash — confirm the exact call on a real machine.
    """

    Settings: ClassVar[type] = VietTtsOptions
    sample_rate = 24000
    _tts: Any

    def load(self) -> None:
        try:
            from viettts.tts import TTS
        except ImportError as exc:
            raise RequestError(f"the viettts package is not importable: {exc}") from exc
        self._tts = TTS(model_dir=str(self.model_dir)) if self.model_dir.is_dir() else TTS()

    def speak(self, text: str, voice: str, *, speed: float) -> bytes:
        import numpy

        try:
            spoken = self._tts.tts(text, voice=voice, speed=speed)
            return self.pcm16([numpy.asarray(spoken, dtype=numpy.float32).reshape(-1)])
        except Exception as exc:  # noqa: BLE001 - a package-version mismatch, said plainly
            raise RequestError(f"viet-tts synthesis failed: {type(exc).__name__}: {exc}") from exc
