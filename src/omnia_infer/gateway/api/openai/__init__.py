"""``/v1``, OpenAI-compatible, one router per resource (§2.8).

    chat.py                 ChatRouter          POST /v1/chat/completions
    completions.py          CompletionsRouter   POST /v1/completions
    embeddings.py           EmbeddingsRouter     POST /v1/embeddings
    audio.py                AudioRouter  POST /v1/audio/transcriptions, /v1/audio/speech,
                                         GET /v1/audio/voices, and the live sockets
                                         /v1/audio/stream, /v1/audio/activity
    images.py               ImagesRouter        POST /v1/images/generations, /v1/ocr
    models.py               ModelsRouter        GET /v1/models, /v1/models/{id}
    stream_relay.py      StreamRelay: a streamed reply that touches its worker when it ends, and
                         feeds its usage tap (tenancy)
"""

from omnia_infer.gateway.api.openai.audio import AudioRouter
from omnia_infer.gateway.api.openai.chat import ChatRouter
from omnia_infer.gateway.api.openai.completions import CompletionsRouter
from omnia_infer.gateway.api.openai.embeddings import EmbeddingsRouter
from omnia_infer.gateway.api.openai.images import ImagesRouter
from omnia_infer.gateway.api.openai.models import ModelsRouter
from omnia_infer.gateway.pipeline.stream_relay import StreamRelay

__all__ = ["AudioRouter", "ChatRouter", "CompletionsRouter", "EmbeddingsRouter", "ImagesRouter",
           "ModelsRouter", "StreamRelay"]
