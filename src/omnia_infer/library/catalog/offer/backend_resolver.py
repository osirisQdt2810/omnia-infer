"""Which engine serves a catalog model in a mode, here.

    BackendResolver   (model, mode, Environment) -> ModelVariant: the catalog's order, then the
                      operator's ``[backends]`` override (D6), past an engine this machine found
                      it cannot run
    ModelOffer        resolve(spec, mode, env) -> ModelVariant, or NoVariantForMode — the one
                      place ``prepare``/``fetch``/``pick`` all ask
    NoVariantForMode  no engine serves the model in that mode here
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Mapping, Optional

from omnia_infer.client.schemas.values import Mode
from omnia_infer.engines.registry import ENGINES

if TYPE_CHECKING:
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.library.catalog.models import ModelSpec, ModelVariant


class BackendResolver:
    def __init__(self, backends: Mapping[str, tuple[str, ...]] = (),
                 unable: Callable[[str], str] = lambda _engine: "") -> None:
        """``unable(engine)``: why it cannot run here though it is installed
        (``InstallRecord.unable``); "" where nothing says so."""
        #: ``{"text.gpu": ("vllm", "llamacpp")}`` — an operator's preferred order; empty = the
        #: catalog's own.
        self._backends = dict(backends)
        self._unable = unable

    def variant(self, model: "ModelSpec", mode: Mode,
               env: "Environment") -> Optional["ModelVariant"]:
        """The first variant of ``model`` whose engine both serves ``mode`` here and has a
        matching variant for ``mode``; None when none does."""
        for engine_name in self._order(model, mode):
            variant = next((v for v in model.variants if v.engine == engine_name), None)
            if variant is None or mode not in variant.modes:
                continue
            if not any(env.platform.matches(pattern) for pattern in variant.platforms):
                continue
            engine = ENGINES.get(engine_name)()
            if engine.support(mode, env).supported \
                    and not (engine.must_import and self._unable(engine_name)):
                return variant
        return None

    def _order(self, model: "ModelSpec", mode: Mode) -> list[str]:
        catalog_order = [v.engine for v in model.variants]
        override = self._backends.get(f"{model.kind.value}.{mode.value}")
        if not override:
            return catalog_order
        return [e for e in override if e in catalog_order] + [
            e for e in catalog_order if e not in override]


class NoVariantForMode(Exception):
    """No engine serves a model in a mode here (D6: a model/mode pair, never an engine name).
    The catalog only says so; the caller catches this and raises
    :class:`~omnia_infer.core.failures.ModeUnsupported` with the same
    ``model_id``/``mode``, its own ``reason_code="no_build"``."""

    def __init__(self, model_id: str, mode: str) -> None:
        super().__init__(f"{model_id!r} has no build for {mode} here")
        self.model_id = model_id
        self.mode = mode


class ModelOffer:
    def __init__(self, backend_resolver: "BackendResolver") -> None:
        self.backend_resolver = backend_resolver

    def resolve(self, spec: "ModelSpec", mode: Mode, env: "Environment") -> "ModelVariant":
        """The variant that serves ``spec`` in ``mode`` here.

        Raises:
            NoVariantForMode: no engine serves ``spec`` in ``mode`` on this machine.
        """
        variant = self.try_resolve(spec, mode, env)
        if variant is None:
            raise NoVariantForMode(spec.id, mode.value)
        return variant

    def try_resolve(self, spec: "ModelSpec", mode: Mode,
                    env: "Environment") -> Optional["ModelVariant"]:
        """``resolve``, without raising: None where it would have (a listing's own use, where
        "no engine for this mode" is a state to show, not a refusal)."""
        return self.backend_resolver.variant(spec, mode, env)
