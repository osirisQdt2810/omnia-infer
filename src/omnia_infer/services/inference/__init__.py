"""The ``/v1`` surface's application layer: no FastAPI, no httpx in its own signatures.

    inference_service.py InferenceService: chat/complete/embed/transcribe/speak/image
    model_resolver.py     ModelResolver: (kind, requested id) -> the model id to use
    upstream_call.py       UpstreamCall: method, path, body, headers, streaming (value)
    voice_directory.py     VoiceDirectory: voices of every served TTS model, from the catalog
"""

from omnia_infer.services.inference.inference_service import InferenceService
from omnia_infer.services.inference.model_resolver import ModelResolver
from omnia_infer.services.inference.upstream_call import UpstreamCall
from omnia_infer.services.inference.voice_directory import VoiceDirectory

__all__ = ["InferenceService", "ModelResolver", "UpstreamCall", "VoiceDirectory"]
