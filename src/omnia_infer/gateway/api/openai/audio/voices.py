"""``VoicesRouter``: ``GET /v1/audio/voices`` (an Omnia extension; OpenAI has no voice listing) and
``GET /v1/audio/neighbours`` (1.3: the words that sound like a word, from the gateway's own
table). Neither reaches a model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fastapi import APIRouter

from omnia_infer.client.schemas.openai.speech import VoiceList
from omnia_infer.client.schemas.openai.transcription import SoundAlikes

if TYPE_CHECKING:
    from omnia_infer.gateway.api.openai.audio.sound_alikes.table import SoundAlikeTable
    from omnia_infer.gateway.pipeline.inference import VoiceDirectory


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
