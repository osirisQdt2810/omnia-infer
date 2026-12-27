"""``TextToSpeechEngine``: what every engine of this kind offers the gateway. Text in, speech
out."""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import Engine


class TextToSpeechEngine(Engine):
    kind: ClassVar[Kind] = Kind.TTS
    speech_path: ClassVar[str] = "/v1/audio/speech"
    formats: ClassVar[tuple[str, ...]] = ("mp3", "wav")

    def voices(self, spec: Any) -> list:
        """Every voice this model's catalog entry declares; an engine that narrows it (a
        single-speaker Piper voice already is one) overrides this."""
        return list(getattr(spec, "voices", ()))
