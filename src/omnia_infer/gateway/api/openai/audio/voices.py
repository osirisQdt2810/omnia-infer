"""``VoicesRouter``: ``GET /v1/audio/voices`` (an Omnia extension; OpenAI has no voice listing) and
``GET /v1/audio/neighbours`` (1.3: the words that sound like a word, from the gateway's own
table). Neither reaches a model.

Holds: ``VoiceDirectory`` (the voices of a TTS model, from the catalog) and ``VoicesRouter``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fastapi import APIRouter

from omnia_infer.client.schemas.openai.speech import VoiceInfo, VoiceList
from omnia_infer.client.schemas.openai.transcription import SoundAlikes
from omnia_infer.core.errors import NotConfigured

if TYPE_CHECKING:
    from omnia_infer.core.contracts.admission.directory import ModelDirectory
    from omnia_infer.gateway.api.openai.audio.sound_alikes.table import SoundAlikeTable
    from omnia_infer.library.catalog import ModelCatalog


class VoiceDirectory:
    def __init__(self, catalog: "ModelCatalog", installed_models: "ModelDirectory") -> None:
        self.catalog = catalog
        self.installed_models = installed_models

    def voices(self, model_id: str = "") -> VoiceList:
        """``model_id``'s voices; for "", the first installed TTS model's."""
        if not model_id:
            try:
                model_id = self.installed_models.resolve("tts", "").id
            except NotConfigured:
                return VoiceList(model="")
        try:
            spec = self.catalog.get(model_id)
        except KeyError:
            return VoiceList(model=model_id)
        voices = tuple(VoiceInfo(id=v.id, language=v.language, gender=v.gender, name=v.name)
                      for v in spec.voices)
        return VoiceList(model=spec.id, voices=voices)


class VoicesRouter:
    def __init__(self, voices: "VoiceDirectory",
                 sound_alikes: Optional["SoundAlikeTable"] = None) -> None:
        self.voices_directory = voices
        self.sound_alikes = sound_alikes

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/audio/voices", self.voices, methods=["GET"],
                             response_model=VoiceList)
        router.add_api_route("/v1/audio/neighbours", self.neighbours, methods=["GET"],
                             response_model=SoundAlikes)
        return router

    async def voices(self, model: str = "") -> VoiceList:
        return self.voices_directory.voices(model)

    async def neighbours(self, word: str, limit: int = 3, language: str = "en") -> SoundAlikes:
        """The words that sound like ``word`` (at most ``limit``, up to 8), most alike and most
        common first; none for a word the table does not hold, or a language other than
        English."""
        if self.sound_alikes is None:
            return SoundAlikes(word=word, language=language)
        return self.sound_alikes.neighbours(word, limit, language)
