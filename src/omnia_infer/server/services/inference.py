"""The ``/v1`` surface's application layer: no FastAPI, no httpx in its own signatures.

    UpstreamCall      method, path, body, headers, streaming (a value)
    RequestResolver   where a request's model and mode are resolved, and its pool made sure of
                      (in process the installed models; in a gateway worker the route table,
                      else the coordinator)
    ModelResolver     a request -> the model and mode it runs on (its ``model``, its mode
                      header), over this server's installed models
    VoiceDirectory    voices of a TTS model, from the catalog
    Forwarder         what a request is forwarded through (the coordinator's ModelManager in
                      process): the gateway never names the coordinator (L15)
    ReplicaHandle     the replica a reply came from, as the relay tells it its stream ended
    Forwarded         what a forwarded request came back with: the reply, its replica, and
                      (under tenancy, or after a precise route, for a stream) the tap that
                      charges what it used and pairs the predicted cached tokens with it
    InferenceService  chat/complete/embed/transcribe/speak/image, forwarded to a worker, with
                      the request's id (``X-Request-Id``) for the engine to adopt; under
                      tenancy admitted through the quota gate first, in its tenant's fair turn
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Protocol

from omnia_infer.client.schemas.openai.speech import VoiceInfo, VoiceList
from omnia_infer.client.schemas.values import MODE_HEADER, Mode, ModelRef
from omnia_infer.core.errors import BadRequest, Forbidden, NotConfigured
from omnia_infer.core.multipart_form import FormError, MultipartForm
from omnia_infer.core.telemetry import REQUEST_ID_HEADER, RequestContext
from omnia_infer.devices import DevicesInUse
from omnia_infer.inference.engines.launch import InsufficientMemory
from omnia_infer.inference.serving.quota.source import ModelNotAllowed, OverQuota
from omnia_infer.inference.serving.quota.usage import Usage, UsageTap
from omnia_infer.inference.serving.replicas.fairness import Flow
from omnia_infer.inference.serving.replicas.request_queue import (
    Displaced,
    LoadTimeout,
    QueueFull,
)
from omnia_infer.inference.serving.routing.saturation import Saturated
from omnia_infer.inference.serving.routing.table.source import EnsureRefused
from omnia_infer.server.services.failures import (
    DisplacedFailure,
    EngineBusyFailure,
    GpuUnavailable,
    ModelNotReady,
    QueueFullFailure,
    RateLimited,
    SaturatedFailure,
)

if TYPE_CHECKING:
    from omnia_infer.core.errors import InferFailure
    from omnia_infer.inference.catalog import ModelCatalog
    from omnia_infer.inference.serving.metrics import RefMeter
    from omnia_infer.inference.serving.quota.gate import QuotaGate
    from omnia_infer.server.services.installed_models import InstalledModels
    from omnia_infer.server.services.metrics import GatewayMetrics
    from omnia_infer.server.services.tenancy.metrics import TenantMetrics

#: Seconds a client is told to wait before asking again for a model still loading.
_LOADING_RETRY_AFTER = 15
#: The kinds whose replies say (or let the gate estimate) what they used; any other kind is
#: counted as requests only.
_TOKEN_KINDS = frozenset({"text", "embeddings"})
#: What serving answers when it cannot take a request now.
_NOT_NOW = (Saturated, LoadTimeout, QueueFull, InsufficientMemory, DevicesInUse, EnsureRefused)


@dataclasses.dataclass(frozen=True)
class UpstreamCall:
    method: str
    path: str
    body: bytes
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: Whether the reply may be ``text/event-stream`` and should be relayed chunk by chunk.
    streaming: bool = False


class RequestResolver(Protocol):
    """Where a request's model and mode are resolved, and its pool made sure of."""

    async def resolve(self, kind: str, call: UpstreamCall) -> ModelRef:
        """The model and mode ``call`` runs on.

        Raises:
            ~omnia_infer.core.errors.InferFailure: it names none this server can run.
        """
        ...

    async def ensure(self, ref: ModelRef) -> None:
        """``ref``'s pool registered (built once; its replica starts when a request needs it).

        Raises:
            ~omnia_infer.core.errors.InferFailure: it cannot run as configured.
        """
        ...


class ModelResolver:
    """The one place a request's model and mode are read: the body's ``model`` (a bare id) and
    the ``X-Omnia-Mode`` header, which never reaches an engine. Its coroutines never await:
    resolving stays one synchronous step of the request, as before they were coroutines."""

    def __init__(self, installed_models: "InstalledModels") -> None:
        self.installed_models = installed_models

    async def resolve(self, kind: str, call: UpstreamCall) -> ModelRef:
        """The model and mode ``call`` runs on.

        Raises:
            BadRequest: the mode header is neither ``cpu`` nor ``gpu``.
            ~omnia_infer.core.errors.InferFailure: whatever
                :meth:`InstalledModels.resolve` refuses it with.
        """
        headers = {k.lower(): v for k, v in call.headers.items()}
        model_id = self.requested_model(call.body, headers.get("content-type", ""))
        return self.named(kind, model_id, self.requested_mode(headers))

    def named(self, kind: str, model_id: str, mode: Optional[Mode]) -> ModelRef:
        """The model and mode a request for ``kind`` naming ``model_id`` (and ``mode``) runs on.

        Raises:
            ~omnia_infer.core.errors.InferFailure: whatever
                :meth:`InstalledModels.resolve` refuses it with.
        """
        return self.installed_models.resolve(kind, model_id, mode)

    async def ensure(self, ref: ModelRef) -> None:
        """``ref``'s pool registered (:meth:`InstalledModels.ensure`)."""
        self.installed_models.ensure(ref)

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
                      headers: dict, *, flow: Optional[Flow] = None) -> tuple:
        """``(response, replica)``: the replica a :class:`ReplicaHandle`; ``flow``: who it is
        for (tenancy only)."""
        ...


class ReplicaHandle(Protocol):
    """The replica a reply came from: what its cached tokens are recorded into, and how it is
    told a streamed reply has ended."""

    meter: "RefMeter"

    def finish_stream(self) -> None:
        """A streamed reply from it has ended."""
        ...


@dataclasses.dataclass(frozen=True)
class Forwarded:
    """A forwarded request's reply and the replica it ran on (told once a streamed reply ends);
    under tenancy or after a precise route (D25), a streamed reply's :class:`UsageTap`, fed and
    closed by the relay."""

    response: Any
    worker: ReplicaHandle
    usage: Optional[UsageTap] = None


class InferenceService:
    def __init__(self, model_manager: Forwarder, resolver: RequestResolver,
                metrics: "GatewayMetrics", *, quota: Optional["QuotaGate"] = None,
                tenant_metrics: Optional["TenantMetrics"] = None) -> None:
        """``model_manager``: what requests are forwarded through (the coordinator in process,
        or a gateway worker's broker link); ``resolver``: where their models are resolved.
        ``quota``: tenancy's gate (``[tenants]``); None, every request goes straight on, as
        before tenancy."""
        self.model_manager = model_manager
        self.resolver = resolver
        self.metrics = metrics
        self.quota = quota
        self.tenant_metrics = tenant_metrics

    async def call(self, kind: str, call: UpstreamCall) -> Forwarded:
        """Forward ``call`` to the model it names (or the kind's first installed), in the mode
        it asks for (or the mode policy's), loading it first if it is not running.

        The request being served (its :class:`RequestContext`) is labelled with the model and
        mode, and its id reaches the engine in ``X-Request-Id``, in place of any the client
        sent: vLLM adopts it as its own request id.

        Under tenancy (:attr:`quota`) the request is admitted through the gate for the
        request's tenant first, then waits in its tenant's fair turn; a refusal from serving
        gives the request back, and what a reply used is charged once it is over (a stream's
        by its tap, when the relay ends).

        Returns:
            The reply and its worker (told once a streamed reply ends), with a streamed reply's
            usage tap under tenancy.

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
            RateLimited: (tenancy) its tenant is over a limit (429 ``rate_limited``,
                Retry-After).
            Forbidden: (tenancy) its tenant may not use the model.
            DisplacedFailure: (tenancy) its place in a full waiting room went to a tenant
                under its share (429 ``queue_full``, ``reason`` ``fair_share``).
        """
        ref = await self.resolver.resolve(kind, call)
        context = RequestContext.current()
        if context is not None:
            context.label(ref.id, ref.mode.value)
        await self.resolver.ensure(ref)
        if self.quota is not None:
            return await self._admitted(kind, ref, call, context)
        try:
            response, worker = await self.model_manager.forward(
                ref, call.method, call.path, call.body, self._forwarded(call.headers, context))
        except _NOT_NOW as exc:
            failure = self._refusal(ref, exc)
            self.metrics.refused(ref, failure.code)
            raise failure from exc
        pairs = self._pairs(kind, worker, context)
        if not pairs:
            return Forwarded(response, worker)
        if "text/event-stream" in response.headers.get("content-type", ""):
            return Forwarded(response, worker, UsageTap(len(call.body), ends=pairs))
        usage = UsageTap.of_body(response.content, len(call.body))
        for pair in pairs:
            pair(usage)
        return Forwarded(response, worker)

    @staticmethod
    def _pairs(kind: str, worker: ReplicaHandle,
               context: Optional[RequestContext]) -> list[Callable[[Usage], None]]:
        """What a precise route's prediction (D25) is paired with the reply's usage by: the
        predicted and the reported cached tokens counted together, when the engine reports
        them; nothing when the route predicted nothing."""
        if context is None or context.prefix is None or kind not in _TOKEN_KINDS:
            return []
        predicted, _prompt = context.prefix

        def paired(usage: Usage) -> None:
            if usage.cached_tokens is not None and not usage.estimated:
                worker.meter.cached_tokens(predicted, usage.cached_tokens,
                                           usage.prompt_tokens)

        return [paired]

    async def _admitted(self, kind: str, ref: ModelRef, call: UpstreamCall,
                        context: Optional[RequestContext]) -> Forwarded:
        """:meth:`call` under tenancy: through the gate, in the tenant's fair turn."""
        assert self.quota is not None
        tenant = context.tenant if context is not None else ""
        try:
            admission = await self.quota.admit(tenant, ref.id)
        except ModelNotAllowed as exc:
            self._decided(tenant, "model")
            raise Forbidden(f"this token's tenant may not use {ref.id!r}",
                            model=ref.id) from exc
        except OverQuota as exc:
            self._decided(tenant, "rate_limited")
            raise RateLimited(str(exc), tenant=tenant, limit=exc.limit.value,
                              retry_after=exc.retry_after) from exc
        self._decided(tenant, "admitted")
        flow = Flow(tenant, admission.terms.weight or 1.0, admission.terms.priority.rank)
        handed_over = False
        try:
            try:
                response, worker = await self.model_manager.forward(
                    ref, call.method, call.path, call.body,
                    self._forwarded(call.headers, context), flow=flow)
            except _NOT_NOW as exc:
                admission.refund()
                failure = self._refusal(ref, exc)
                if isinstance(exc, Displaced):
                    self._decided(tenant, "displaced")
                self.metrics.refused(ref, failure.code)
                raise failure from exc
            streamed = "text/event-stream" in response.headers.get("content-type", "")
            pairs = self._pairs(kind, worker, context)
            if streamed and kind in _TOKEN_KINDS:
                handed_over = True
                return Forwarded(response, worker, UsageTap(len(call.body),
                                                            ends=[admission.end, *pairs]))
            handed_over = True
            usage = (UsageTap.of_body(response.content, len(call.body))
                     if kind in _TOKEN_KINDS and not streamed else None)
            admission.end(usage)
            for pair in pairs if usage is not None else ():
                pair(usage)
            return Forwarded(response, worker)
        finally:
            if not handed_over:
                admission.end(None)

    def _decided(self, tenant: str, decision: str) -> None:
        if self.tenant_metrics is not None:
            self.tenant_metrics.decided(tenant, decision)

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
        if isinstance(exc, Displaced):
            return DisplacedFailure(str(exc))
        if isinstance(exc, LoadTimeout):
            return ModelNotReady(f"{ref.id!r} is still loading: {exc}", model=ref.id,
                                 mode=ref.mode.value, missing="load",
                                 retry_after=_LOADING_RETRY_AFTER)
        if isinstance(exc, QueueFull):
            return QueueFullFailure(str(exc))
        if isinstance(exc, (InsufficientMemory, DevicesInUse)):
            return GpuUnavailable(str(exc), reason_code=exc.reason_code)
        return EngineBusyFailure(f"{ref.id!r} cannot start right now: {exc}")
