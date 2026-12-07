"""``BackendResolver``: which engine serves a model in a mode (D6) — the catalog's order, then
the operator's ``[backends]`` override."""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Optional

from omnia_infer_client.schemas.common import Mode

from omnia_infer.inference.engines import ENGINES

if TYPE_CHECKING:
    from omnia_infer.catalog.model_spec import ModelSpec
    from omnia_infer.catalog.model_variant import ModelVariant
    from omnia_infer.devices.machine import Environment


class BackendResolver:
    def __init__(self, backends: Mapping[str, tuple[str, ...]] = ()) -> None:
        #: ``{"text.gpu": ("vllm", "llamacpp")}`` — an operator's preferred order; empty = the
        #: catalog's own.
        self._backends = dict(backends)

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
            support = ENGINES.get(engine_name)().support(mode, env)
            if support.supported:
                return variant
        return None

    def _order(self, model: "ModelSpec", mode: Mode) -> list[str]:
        catalog_order = [v.engine for v in model.variants]
        override = self._backends.get(f"{model.kind.value}.{mode.value}")
        if not override:
            return catalog_order
        return [e for e in override if e in catalog_order] + [
            e for e in catalog_order if e not in override]
