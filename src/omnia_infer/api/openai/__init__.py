"""``/v1``, OpenAI-compatible, one router per resource (§2.8).

    chat_router.py          ChatRouter          POST /v1/chat/completions
    completions_router.py   CompletionsRouter   POST /v1/completions
    embeddings_router.py    EmbeddingsRouter     POST /v1/embeddings
    audio_router.py         AudioRouter  POST /v1/audio/transcriptions, /v1/audio/speech,
                                         GET /v1/audio/voices
    images_router.py        ImagesRouter        POST /v1/images/generations
    models_router.py        ModelsRouter        GET /v1/models, /v1/models/{id}
"""

from omnia_infer.api.openai.audio_router import AudioRouter
from omnia_infer.api.openai.chat_router import ChatRouter
from omnia_infer.api.openai.completions_router import CompletionsRouter
from omnia_infer.api.openai.embeddings_router import EmbeddingsRouter
from omnia_infer.api.openai.images_router import ImagesRouter
from omnia_infer.api.openai.models_router import ModelsRouter

__all__ = ["AudioRouter", "ChatRouter", "CompletionsRouter", "EmbeddingsRouter", "ImagesRouter",
           "ModelsRouter"]
