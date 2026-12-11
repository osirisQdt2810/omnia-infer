"""The ``/v1`` surface's application layer: no FastAPI, no httpx in its own signatures.

    UpstreamCall      method, path, body, headers, streaming (a value)
    ModelResolver     a request -> the model and mode it runs on (its ``model``, its mode header)
    VoiceDirectory    voices of a TTS model, from the catalog
    Forwarder         what a request is forwarded through (the coordinator's ModelManager in
                      process): the gateway never names the coordinator (L15)
    InferenceService  chat/complete/embed/transcribe/speak/image, forwarded to a worker, with
                      the request's id (``X-Request-Id``) for the engine to adopt
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Mapping, Optional, Protocol

from omnia_infer.client.schemas.openai.speech import VoiceInfo, VoiceList
from omnia_infer.client.schemas.values import MODE_HEADER, Mode, ModelRef
from omnia_infer.core.errors import BadRequest, NotConfigured
from omnia_infer.core.multipart_form import FormError, MultipartForm
from omnia_infer.core.telemetry import REQUEST_ID_HEADER, RequestContext
from omnia_infer.devices import DevicesInUse
from omnia_infer.inference.engines.launch import InsufficientMemory
from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout, QueueFull
from omnia_infer.inference.serving.routing.saturation import Saturated
from omnia_infer.inference.serving.routing.table.source import EnsureRefused
from omnia_infer.server.services.failures import (
    EngineBusyFailure,
    GpuUnavailable,
    ModelNotReady,
    QueueFullFailure,
    SaturatedFailure,
)

if TYPE_CHECKING:
    from omnia_infer.core.errors import InferFailure
    from omnia_infer.inference.catalog import ModelCatalog
    from omnia_infer.server.services.installed_models import InstalledModels
    from omnia_infer.server.services.metrics import GatewayMetrics

#: Seconds a client is told to wait before asking again for a model still loading.
_LOADING_RETRY_AFTER = 15


@dataclasses.dataclass(frozen=True)
class UpstreamCall:
    method: str
    path: str
    body: bytes
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: Whether the reply may be ``text/event-stream`` and should be relayed chunk by chunk.
    streaming: bool = False


class ModelResolver:
    """The one place a request's model and mode are read: the body's ``model`` (a bare id) and
    the ``X-Omnia-Mode`` header, which never reaches an engine."""

    def __init__(self, installed_models: "InstalledModels") -> None:
        self.installed_models = installed_models

    def resolve(self, kind: str, call: UpstreamCall) -> ModelRef:
        """The model and mode ``call`` runs on.

        Raises:
            BadRequest: the mode header is neither ``cpu`` nor ``gpu``.
            ~omnia_infer.core.errors.InferFailure: whatever
                :meth:`InstalledModels.resolve` refuses it with.
        """
        headers = {k.lower(): v for k, v in call.headers.items()}
        model_id = self.requested_model(call.body, headers.get("content-type", ""))
        return self.installed_models.resolve(kind, model_id, self.requested_mode(headers))

    @staticmethod
    def requested_model(body: bytes, content_type: str = "") -> str:
        """The ``model`` a request names: a JSON body's, or a multipart form's; "" for none."""
        if MultipartForm.is_multipart(content_type):
            try:
                return MultipartForm.parse(content_type, body, fields_only=True).get("model")
            except FormError:
                return ""
        try:
            data = json.loads(body) if body else {}
        except ValueError:
            return ""
        return str(data.get("model") or "") if isinstance(data, dict) else ""

    @staticmethod
    def requested_mode(headers: Mapping[str, str]) -> Optional[Mode]:
        """The mode the ``X-Omnia-Mode`` header names; None when there is none.

        Raises:
            BadRequest: it names something other than ``cpu`` or ``gpu``.
        """
        wanted = MODE_HEADER.lower()
        raw = next((v for k, v in headers.items() if k.lower() == wanted), "").strip().lower()
        if not raw:
            return None
        try:
            return Mode(raw)
        except ValueError:
            raise BadRequest(f"{MODE_HEADER} must be \"cpu\" or \"gpu\", not {raw!r}",
                             param=MODE_HEADER) from None


class VoiceDirectory:
    def __init__(self, catalog: "ModelCatalog", installed_models: "InstalledModels") -> None:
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


class Forwarder(Protocol):
    """Forwards one request to a replica of ``ref``, starting one first if none runs."""

    async def forward(self, ref: ModelRef, method: str, path: str, body: bytes,
                      headers: dict) -> tuple:
        """``(response, worker)``."""
        ...


class InferenceService:
    def __init__(self, model_manager: Forwarder, resolver: ModelResolver,
                installed_models: "InstalledModels", metrics: "GatewayMetrics") -> None:
        self.model_manager = model_manager
        self.resolver = resolver
        self.installed_models = installed_models
        self.metrics = metrics

    async def call(self, kind: str, call: UpstreamCall) -> tuple:
        """Forward ``call`` to the model it names (or the kind's first installed), in the mode
        it asks for (or the mode policy's), loading it first if it is not running.

        The request being served (its :class:`RequestContext`) is labelled with the model and
        mode, and its id reaches the engine in ``X-Request-Id``, in place of any the client
        sent: vLLM adopts it as its own request id.

        Returns:
            ``(response, worker)`` — the worker is told once a streamed reply ends.

        Raises:
            ~omnia_infer.core.errors.InferFailure: the resolver's refusals
                (``unknown_model``, ``model_not_offered``, ``model_not_prepared``,
                ``model_not_installed``, ``bad_request``, ``not_configured``).
            ModelNotReady: still loading (or waiting for room to load) after ``[queue]
                load_wait_seconds``; the load goes on (``Retry-After``).
            QueueFullFailure: its waiting room is full (``Retry-After``).
            SaturatedFailure: every replica of it has too many requests waiting, and
                ``[routing] saturation`` is ``enforce`` (429, ``queue_full``, ``Retry-After``).
            GpuUnavailable: the device chosen for it lacks the memory it needs right now
                (``insufficient_memory``, its start included), or every GPU is in use by
                another user (``in_use_by_another_user``, ``[devices] exclusive``).
            EngineBusyFailure: no GPU it may use can take it, and nothing of this server's own
                could make room (``engine_busy``, Retry-After).
        """
        ref = self.resolver.resolve(kind, call)
        context = RequestContext.current()
        if context is not None:
            context.label(ref.id, ref.mode.value)
        self.installed_models.ensure(ref)
        try:
            return await self.model_manager.forward(ref, call.method, call.path, call.body,
                                                    self._forwarded(call.headers, context))
        except (Saturated, LoadTimeout, QueueFull, InsufficientMemory, DevicesInUse,
                EnsureRefused) as exc:
            failure = self._refusal(ref, exc)
            self.metrics.refused(ref, failure.code)
            raise failure from exc

    @staticmethod
    def _forwarded(headers: Mapping[str, str],
                   context: Optional[RequestContext]) -> dict[str, str]:
        """``headers``, with the request's own id in place of any spelling of the client's."""
        if context is None:
            return dict(headers)
        wanted = REQUEST_ID_HEADER.lower()
        forwarded = {k: v for k, v in headers.items() if k.lower() != wanted}
        forwarded[REQUEST_ID_HEADER] = context.request_id
        return forwarded

    @staticmethod
    def _refusal(ref: ModelRef, exc: Exception) -> "InferFailure":
        """The serving layer's "not now", as the failure the client is answered with."""
        if isinstance(exc, Saturated):
            return SaturatedFailure(str(exc), retry_after=exc.retry_after)
        if isinstance(exc, LoadTimeout):
            return ModelNotReady(f"{ref.id!r} is still loading: {exc}", model=ref.id,
                                 mode=ref.mode.value, missing="load",
                                 retry_after=_LOADING_RETRY_AFTER)
        if isinstance(exc, QueueFull):
            return QueueFullFailure(str(exc))
        if isinstance(exc, (InsufficientMemory, DevicesInUse)):
            return GpuUnavailable(str(exc), reason_code=exc.reason_code)
        return EngineBusyFailure(f"{ref.id!r} cannot start right now: {exc}")
