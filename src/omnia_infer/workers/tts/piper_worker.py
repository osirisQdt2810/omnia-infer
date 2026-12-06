"""``PiperWorker``: piper-tts, CPU, one voice per model (its ``.onnx`` + ``.onnx.json`` pair).

Ported from Omnia's ``core/providers/tts/local/piper.py`` (:class:`PiperVoiceRunner`): piper's
own package synthesizes in-process (its native ``onnxruntime`` lives in this engine's own venv,
not Anki's interpreter — that boundary is what ADR-005 used to enforce with a managed sidecar;
here the venv IS the process).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class RequestError(ValueError):
    """A request this worker refuses (no text, an unreadable voice)."""


class PiperWorker:
    """One piper voice, loaded once; ``speak`` returns raw 16-bit PCM for
    :class:`~omnia_infer.workers.common.AudioEncoder` to wrap."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self._voice: Any = None

    @property
    def loaded(self) -> bool:
        return self._voice is not None

    @property
    def sample_rate(self) -> int:
        config = getattr(self._voice, "config", None)
        return int(getattr(config, "sample_rate", 22050)) if config is not None else 22050

    def load(self) -> None:
        if not Path(self.model_path).is_file():
            raise RequestError(f"no piper voice at {self.model_path}")
        from piper import PiperVoice

        self._voice = PiperVoice.load(self.model_path)

    def speak(self, text: str, *, length_scale: float = 1.0) -> bytes:
        if not text.strip():
            raise RequestError("nothing to speak in this text")
        config = getattr(self._voice, "config", None)
        if length_scale != 1.0 and config is not None and hasattr(config, "length_scale"):
            config.length_scale = length_scale
        chunks = [chunk.audio_int16_bytes for chunk in self._voice.synthesize(text)]
        return b"".join(chunks)
