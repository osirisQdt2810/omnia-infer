"""``VoiceDirectory``: voices of every served TTS model, from the catalog — never starts a
worker to ask it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnia_infer_client.schemas.openai.speech import VoiceInfo, VoiceList

if TYPE_CHECKING:
    from omnia_infer.inference.catalog import ModelCatalog
    from omnia_infer.inference.serving import ModelManager


class VoiceDirectory:
    def __init__(self, catalog: "ModelCatalog", model_manager: "ModelManager") -> None:
        self.catalog = catalog
        self.model_manager = model_manager

    def voices(self, model_id: str = "") -> VoiceList:
        resolved = model_id or self.model_manager.route("tts", "")
        if not resolved:
            return VoiceList(model="")
        try:
            spec = self.catalog.get(resolved)
        except KeyError:
            return VoiceList(model=resolved)
        voices = tuple(VoiceInfo(id=v.id, language=v.language, gender=v.gender, name=v.name)
                      for v in spec.voices)
        return VoiceList(model=resolved, voices=voices)
