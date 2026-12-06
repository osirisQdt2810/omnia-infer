"""``InferenceService``: chat/complete/embed/transcribe/speak/image — resolves the model, then
forwards through :class:`~omnia_infer.serving.ModelManager`.

Inference never downloads (§2.6): a model whose selection/prepare job is still running answers
``model_not_ready``, not a lazy fetch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnia_infer.services.failures import ModelNotReady, NotConfigured
from omnia_infer.services.inference.model_resolver import ModelResolver
from omnia_infer.services.inference.upstream_call import UpstreamCall

if TYPE_CHECKING:
    from omnia_infer.install import ModelLibrary
    from omnia_infer.serving import ModelManager


class InferenceService:
    def __init__(self, model_manager: "ModelManager", resolver: ModelResolver,
                model_library: "ModelLibrary") -> None:
        self.model_manager = model_manager
        self.resolver = resolver
        self.model_library = model_library

    async def call(self, kind: str, call: UpstreamCall) -> tuple:
        """Forward ``call`` to the model ``call.body`` names (or the kind's first).

        Returns:
            ``(response, worker)`` — the worker is touched once a streamed reply ends.

        Raises:
            ~omnia_infer.serving.ModelNotServed: a named model is not one of ``kind``.
            NotConfigured: no model of ``kind`` is set up yet.
            ModelNotReady: the model is still being prepared or selected.
        """
        model_id = self.model_manager.route(kind, ModelResolver.requested_model(
            call.body, call.headers.get("content-type", "")))
        if model_id is None:
            raise NotConfigured(f"no {kind} model is set up on this server yet; an admin can "
                               "choose one (PUT /admin/selection)")
        entry = self.model_library.entry(model_id)
        if not entry.weights_present:
            raise ModelNotReady(f"{model_id!r} is still being prepared; try again shortly",
                               model=model_id, mode="", missing="weights")
        return await self.model_manager.forward(model_id, call.method, call.path, call.body,
                                                dict(call.headers))
