"""``/v1``, OpenAI-compatible, one router per resource (§2.8).

    chat.py         ChatRouter          POST /v1/chat/completions
    completions.py  CompletionsRouter   POST /v1/completions
    embeddings.py   EmbeddingsRouter     POST /v1/embeddings
    audio.py        AudioRouter  POST /v1/audio/transcriptions, /v1/audio/speech, GET
                    /v1/audio/voices, and the live sockets /v1/audio/stream, /v1/audio/activity
    images.py       ImagesRouter        POST /v1/images/generations, /v1/ocr
    models.py       ModelsRouter        GET /v1/models, /v1/models/{id}
"""

from omnia_infer.gateway.api.openai.audio.transcription import AudioRouter
from omnia_infer.gateway.api.openai.language.chat import ChatRouter
from omnia_infer.gateway.api.openai.language.completions import CompletionsRouter
from omnia_infer.gateway.api.openai.language.embeddings import EmbeddingsRouter
from omnia_infer.gateway.api.openai.models import ModelsRouter
from omnia_infer.gateway.api.openai.vision.images import ImagesRouter
from omnia_infer.gateway.pipeline.forwarding.stream_relay import StreamRelay

__all__ = ["AudioRouter", "ChatRouter", "CompletionsRouter", "EmbeddingsRouter", "ImagesRouter",
           "ModelsRouter", "StreamRelay"]
