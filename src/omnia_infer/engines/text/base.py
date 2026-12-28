"""``TextEngine``: what every engine of this kind offers the gateway. Text in, text out: how long a
request may be, and what its cache takes."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar, Optional

from omnia_infer.client.schemas.values import Kind
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.base import Engine

if TYPE_CHECKING:
    from omnia_infer.core.home.tables import ContextSettings
    from omnia_infer.engines.launch import ServedModel


class TextEngine(Engine):
    """Text in, text out: how long a request may be, and what its cache takes."""

    kind: ClassVar[Kind] = Kind.TEXT
    has_context: ClassVar[bool] = True

    def unused_context(self, settings: "ContextSettings") -> tuple[str, ...]:
        """The keys ``settings`` names that this engine does not use (each meant for another
        engine): :meth:`with_context` ignores them, and the gateway warns once at start. Every
        key it names unless an engine says otherwise."""
        return settings.named()

    def with_context(self, model: "ServedModel", settings: "ContextSettings",
                     trained: int = 0) -> "ServedModel":
        """``model`` with an operator's context ``settings`` laid over the catalog's, checked;
        a key this engine does not use (:meth:`unused_context`) is ignored. ``trained`` is the
        context the catalog records the model was trained on, for weights that do not say so
        themselves; 0 when it records none.

        Raises:
            ConfigError: a setting this engine uses but cannot run; or one request would get no
                token, or more than the model was trained on.
        """
        settings = settings.without(self.unused_context(settings))
        if not settings:
            return model
        configured = self._apply_context(model, settings)
        window = self.context_tokens(configured)
        said = f'[context."{model.id}"] (ctx_size also from OMNIA_INFER_CTX_SIZE)'
        if window < 1:
            raise ConfigError(f"{said}: ctx_size {configured.ctx_size} over "
                              f"{configured.parallel} parallel slots leaves no room for a request")
        limit = self.trained_context(configured) or trained
        if limit and window > limit:
            raise ConfigError(f"{said}: one request to {model.id!r} would hold {window} tokens, "
                              f"beyond the {limit} it was trained on; lower ctx_size, or raise "
                              "parallel")
        return configured

    def _apply_context(self, model: "ServedModel", settings: "ContextSettings") -> "ServedModel":
        """``settings`` (only keys this engine uses) laid over ``model``, or ``ConfigError`` for
        one it cannot run."""
        return self._laid_over(model, settings)

    @staticmethod
    def _laid_over(model: "ServedModel", settings: "ContextSettings") -> "ServedModel":
        """``model`` with each setting ``settings`` names in place of its own."""
        return dataclasses.replace(model, ctx_size=settings.ctx_size or model.ctx_size,
                                   parallel=settings.parallel or model.parallel,
                                   kv_cache_type=settings.kv_cache_type or model.kv_cache_type)

    def trained_context(self, model: "ServedModel") -> int:
        """The context ``model``'s own weights say it was trained on; 0 where they do not."""
        return 0

    def kv_cache_mib(self, model: "ServedModel") -> Optional[int]:
        """What ``model``'s KV cache takes for its window, as this engine serves it; None where
        the engine cannot tell (placement then keeps the catalog's figure)."""
        return None

    def fitted(self, model: "ServedModel", budget_mib: int) -> "ServedModel":
        """``model`` as it fits in ``budget_mib`` of the machine's memory: unchanged unless an
        engine can serve a shorter window instead of failing to start."""
        return model

    def local_tokenizer(self, model: "ServedModel") -> str:
        """The folder or repository whose tokenizer the routing process may cut ``model``'s prompts
        with (D31); "" where that is left to the engine. Asked of a model whose replicas publish
        their KV events."""
        return ""
