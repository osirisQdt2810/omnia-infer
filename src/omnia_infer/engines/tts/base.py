"""``TextToSpeechEngine``: the kind base every TTS engine shares."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from omnia_infer_client.schemas.common import Kind

from omnia_infer.engines.engine import Engine

if TYPE_CHECKING:
    pass  # ``spec`` below is duck-typed (a catalog ModelSpec): no cross-package import, §3.2


class TextToSpeechEngine(Engine):
    kind: ClassVar[Kind] = Kind.TTS
    speech_path: ClassVar[str] = "/v1/audio/speech"
    formats: ClassVar[tuple[str, ...]] = ("mp3", "wav")

    def voices(self, spec: Any) -> list:
        """Every voice this model's catalog entry declares; an engine that narrows it (a
        single-speaker Piper voice already is one) overrides this."""
        return list(getattr(spec, "voices", ()))
