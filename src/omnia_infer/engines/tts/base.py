"""``TextToSpeechEngine``: text in, speech out."""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import WorkerEngine


class TextToSpeechEngine(WorkerEngine):
    kind: ClassVar[Kind] = Kind.TTS
    speech_path: ClassVar[str] = "/v1/audio/speech"
    formats: ClassVar[tuple[str, ...]] = ("mp3", "wav")

    def voices(self, spec: Any) -> list:
        """Every voice this model's catalog entry declares."""
        return list(getattr(spec, "voices", ()))
