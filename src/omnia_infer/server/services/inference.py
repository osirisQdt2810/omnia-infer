"""The ``/v1`` surface's application layer: no FastAPI, no httpx in its own signatures.

    UpstreamCall      method, path, body, headers, streaming (a value)
    ModelResolver     (kind, requested id) -> the model id to use
    VoiceDirectory    voices of every served TTS model, from the catalog
    InferenceService  chat/complete/embed/transcribe/speak/image, forwarded to a worker
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Mapping, Optional

from omnia_infer.client.schemas.openai.speech import VoiceInfo, VoiceList
from omnia_infer.core.errors import NotConfigured
from omnia_infer.core.multipart_form import FormError, MultipartForm
from omnia_infer.devices import DevicesInUse
from omnia_infer.inference.engines.launch import InsufficientMemory
from omnia_infer.inference.serving import ModelNotServed
from omnia_infer.inference.serving.scheduling.placement import EngineBusy
from omnia_infer.server.services.failures import (
    EngineBusyFailure,
    GpuUnavailable,
    ModelNotReady,
    ModelNotServedFailure,
)

if TYPE_CHECKING:
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.inference.catalog import ModelCatalog
    from omnia_infer.inference.install.state import ModelLibrary
    from omnia_infer.inference.serving import ConfigSwap, ModelManager
    from omnia_infer.server.services.jobs import JobBoard


@dataclasses.dataclass(frozen=True)
class UpstreamCall:
    method: str
    path: str
    body: bytes
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: Whether the reply may be ``text/event-stream`` and should be relayed chunk by chunk.
    streaming: bool = False


class ModelResolver:
    def __init__(self, model_manager: "ModelManager") -> None:
        self.model_manager = model_manager

    def resolve(self, kind: str, body: bytes, content_type: str = "") -> Optional[str]:
        """The model id ``body`` should reach; None when ``kind`` is served by nothing.

        Raises:
            ~omnia_infer.inference.serving.ModelNotServed: the named model is not one of ``kind`` served.
        """
        return self.model_manager.route(kind, self.requested_model(body, content_type))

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


#: A job of this kind, still queued or running, means "nothing of this kind yet" is a
#: mid-flight state (``model_not_ready``), never "never configured" (``not_configured``).
_RECONFIGURING_JOB_KINDS = frozenset({"selection"})


class InferenceService:
    def __init__(self, model_manager: "ModelManager", resolver: ModelResolver,
                model_library: "ModelLibrary", job_board: "JobBoard",
                config_swap: "ConfigSwap", home: "HomeLayout") -> None:
        self.model_manager = model_manager
        self.resolver = resolver
        self.model_library = model_library
        self.home = home
        self.job_board = job_board
        self.config_swap = config_swap

    async def call(self, kind: str, call: UpstreamCall) -> tuple:
        """Forward ``call`` to the model ``call.body`` names (or the kind's first).

        Returns:
            ``(response, worker)`` — the worker is touched once a streamed reply ends.

        Raises:
            ModelNotServedFailure: a named model is not one of ``kind`` this server serves
                (``model_not_served``, 404).
            NotConfigured: no model of ``kind`` is set up yet, and no job is changing that.
            ModelNotReady: the model is still being prepared or selected.
            GpuUnavailable: the device chosen for it lacks the memory it needs right now
                (``insufficient_memory``, its start included), or every GPU is in use by
                another user (``in_use_by_another_user``, ``[devices] exclusive``).
            EngineBusyFailure: its device is taken right now (``engine_busy``, Retry-After).
        """
        try:
            model_id = self.model_manager.route(kind, ModelResolver.requested_model(
                call.body, call.headers.get("content-type", "")))
        except ModelNotServed as exc:
            raise ModelNotServedFailure(str(exc), model=exc.requested) from exc
        if model_id is None:
            if self._reconfiguring(kind):
                raise ModelNotReady(f"no {kind} model is set up yet; a job is still applying "
                                   "a selection", model="", mode="", missing="selection")
            raise NotConfigured(f"no {kind} model is set up on this server yet; an admin can "
                               "choose one (PUT /admin/selection)")
        # A hand-config [[models]] model (operator-managed, never prepared/fetched through
        # here) has no library entry at all; only a catalog-tracked model's weights are ever
        # checked (§2.9: a hand model is ready the moment it is registered).
        if self.model_library.tracks(model_id):
            entry = self.model_library.entry(model_id)
            if not entry.present_in(self.home.model_dir(kind, model_id)):
                raise ModelNotReady(f"{model_id!r} is still being prepared; try again shortly",
                                   model=model_id, mode="", missing="weights")
        # A served model keeps answering while a selection/prepare job for its own kind is
        # merely queued or running — only the brief ApplySelectionStep swap itself (the old
        # pool stopped, the new one registered) makes it genuinely not-ready for a moment.
        if self.config_swap.swapping:
            raise ModelNotReady(f"{model_id!r} is being swapped for a new selection; try "
                               "again shortly", model=model_id, mode="", missing="selection")
        try:
            return await self.model_manager.forward(model_id, call.method, call.path, call.body,
                                                    dict(call.headers))
        except (InsufficientMemory, DevicesInUse) as exc:
            raise GpuUnavailable(str(exc), reason_code=exc.reason_code) from exc
        except EngineBusy as exc:
            raise EngineBusyFailure(f"{model_id!r} cannot start right now: {exc}") from exc

    def _reconfiguring(self, kind: str) -> bool:
        """Whether a ``selection`` job queued or running right now may leave
        ``kind`` not-ready — never an unrelated kind another job happens to be mid-flight on."""
        return any(job.kind in _RECONFIGURING_JOB_KINDS and job.state in ("queued", "running")
                  and (job.affected_kinds is None or kind in job.affected_kinds)
                  for job in self.job_board.list())
