"""``Resolve``: which model a request means, and in which mode. The one place both are read of it:
the body's ``model`` (a bare id) and the ``X-Omnia-Mode`` header, which never reaches an engine.

Holds: ``Models`` (who knows them), ``ModelsHere`` (the coordinator, in this process) and
``Resolve``.
"""

from __future__ import annotations

import abc
import json
from typing import TYPE_CHECKING, Mapping, Optional

from omnia_infer.client.schemas.values import MODE_HEADER, Mode, ModelRef
from omnia_infer.core.errors import BadRequest
from omnia_infer.core.multipart_form import FormError, MultipartForm
from omnia_infer.gateway.pipeline.exchange import Exchange, Forwarded, Onward

if TYPE_CHECKING:
    from omnia_infer.core.contracts.admission.directory import ModelDirectory
    from omnia_infer.gateway.pipeline.exchange import UpstreamCall


class Models(abc.ABC):
    """Which model a request means, and whether it can run."""

    @abc.abstractmethod
    async def resolve(self, kind: str, model_id: str, mode: Optional[Mode]) -> ModelRef:
        """The model and mode a request for ``kind`` naming ``model_id`` ("" for none) and ``mode``
        runs on.

        Raises:
            ~omnia_infer.core.errors.InferFailure: it names none this server can run.
        """

    @abc.abstractmethod
    async def ensure(self, ref: ModelRef) -> None:
        """``ref``'s replicas known to the coordinator (one starts when a request needs it).

        Raises:
            ~omnia_infer.core.errors.InferFailure: it cannot run as configured.
        """


class ModelsHere(Models):
    """Its coroutines never await: resolving stays one synchronous step of the request."""

    def __init__(self, directory: "ModelDirectory") -> None:
        self._directory = directory

    async def resolve(self, kind: str, model_id: str, mode: Optional[Mode]) -> ModelRef:
        return self._directory.resolve(kind, model_id, mode)

    async def ensure(self, ref: ModelRef) -> None:
        self._directory.ensure(ref)


class Resolve:
    def __init__(self, models: Models) -> None:
        self._models = models

    async def __call__(self, exchange: Exchange, onward: Onward) -> Forwarded:
        """The request's log line names the model from here on."""
        ref = exchange.ref = await self.model_of(exchange.call)
        if exchange.context is not None:
            exchange.context.label(ref.id, ref.mode.value)
        await self._models.ensure(ref)
        return await onward(exchange)

    async def model_of(self, call: "UpstreamCall") -> ModelRef:
        """The model and mode ``call`` runs on.

        Raises:
            BadRequest: the mode header is neither ``cpu`` nor ``gpu``.
            ~omnia_infer.core.errors.InferFailure: it names none this server can run.
        """
        headers = {k.lower(): v for k, v in call.headers.items()}
        return await self._models.resolve(
            call.kind, self.model_named(call.body, headers.get("content-type", "")),
            self.mode_named(headers))

    @staticmethod
    def model_named(body: bytes, content_type: str = "") -> str:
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
    def mode_named(headers: Mapping[str, str]) -> Optional[Mode]:
        """The mode the ``X-Omnia-Mode`` header names; None when there is none. ``headers``: their
        names lowercased.

        Raises:
            BadRequest: it names something other than ``cpu`` or ``gpu``.
        """
        raw = headers.get(MODE_HEADER.lower(), "").strip().lower()
        if not raw:
            return None
        try:
            return Mode(raw)
        except ValueError:
            raise BadRequest(f"{MODE_HEADER} must be \"cpu\" or \"gpu\", not {raw!r}",
                             param=MODE_HEADER) from None
