"""The ``/v1`` routes that reach a model, the same in every gateway process: ``bootstrap/app.py``
puts them beside the admin routes of one process, ``worker_app.py`` serves them alone.

    ROUTERS                 each in a file of its own, which says all there is to know of its paths
    permissions()           what a token must allow, path by path
    add_inference_routes()  the routes, on an app
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from fastapi import Depends, FastAPI, Header
from fastapi.params import Depends as DependsType

from omnia_infer.client.schemas.values import MODE_HEADER
from omnia_infer.gateway.api.openai.audio.live import LiveAudioRouter
from omnia_infer.gateway.api.openai.audio.speech import SpeechRouter
from omnia_infer.gateway.api.openai.audio.transcription import TranscriptionRouter
from omnia_infer.gateway.api.openai.audio.voices import VoicesRouter
from omnia_infer.gateway.api.openai.language.chat import ChatRouter
from omnia_infer.gateway.api.openai.language.completions import CompletionsRouter
from omnia_infer.gateway.api.openai.language.embeddings import EmbeddingsRouter
from omnia_infer.gateway.api.openai.vision.images import ImagesRouter
from omnia_infer.gateway.api.openai.vision.ocr import OcrRouter
from omnia_infer.gateway.api.policy.scopes import ScopePolicy

if TYPE_CHECKING:
    from omnia_infer.gateway.api.openai.audio.sound_alikes.table import SoundAlikeTable
    from omnia_infer.gateway.api.openai.audio.voices import VoiceDirectory
    from omnia_infer.gateway.pipeline.pipeline import Pipeline


#: Every route that reaches a model: each says its ``endpoints`` and gives its ``router()``. A new
#: one is one more here.
ROUTERS = (
    ChatRouter, CompletionsRouter, EmbeddingsRouter, TranscriptionRouter, SpeechRouter,
    LiveAudioRouter, ImagesRouter, OcrRouter)

#: What every route that reaches a model may answer while it cannot serve yet: documented once,
#: in the contract, for the clients that retry.
_RETRYABLE = {503: {"description": "Not now: model_not_ready (still loading, or waiting for "
                                   "room to load), gpu_unavailable, engine_busy or queue_full "
                                   "(the error body's code). Retry-After says how many seconds "
                                   "to wait."},
              404: {"description": "model_not_installed: the model is not installed in the "
                                   "mode asked for (X-Omnia-Mode), or in any mode it runs in "
                                   "here."}}


def mode_header() -> DependsType:
    """A model route's ``dependencies=[...]`` entry that documents the ``X-Omnia-Mode``
    request header in the contract; reading it is the pipeline's own (``Resolve``), so this
    does nothing with it."""

    def documented(mode: Optional[str] = Header(
            None, alias=MODE_HEADER,
            description="cpu or gpu: the mode to run the model in. Without it: the mode "
                        "it is loaded in now, else GPU where it is installed and viable, "
                        "else CPU. A mode it is not installed in is 404 "
                        "model_not_installed.")) -> None:
        return None

    return Depends(documented)


def permissions() -> ScopePolicy:
    """What a token must allow, for these routes and the coordinator's own."""
    return ScopePolicy(endpoint for router in ROUTERS for endpoint in router.endpoints)


def add_inference_routes(app: FastAPI, pipeline: "Pipeline",
                     voices: Optional["VoiceDirectory"],
                     sound_alikes: Optional["SoundAlikeTable"] = None) -> None:
    """The ``/v1`` routes that reach a model, on ``app``: what every gateway process
    serves (``voices`` and ``sound_alikes``: where ``GET /v1/audio/voices`` and ``GET
    /v1/audio/neighbours`` read, None where no GET is served)."""
    routers: list[Any] = [router(pipeline) for router in ROUTERS]
    # Beside the speech it is for: the published contract lists the paths in this order.
    routers.insert(ROUTERS.index(SpeechRouter) + 1, VoicesRouter(voices, sound_alikes))
    for routes in routers:
        app.include_router(routes.router(), responses=_RETRYABLE,
                           dependencies=[mode_header()])
