"""``ModelOffer``: a catalog model, a mode, this machine -> the one ``ModelVariant`` that
serves it, or a named refusal — the one place ``prepare``/``fetch``/``pick`` all ask (replacing
three copies of the same ``BackendResolver.variant()`` + "is it None" check)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from omnia_infer_client.schemas.common import Mode

if TYPE_CHECKING:
    from omnia_infer.catalog.model_spec import ModelSpec
    from omnia_infer.catalog.model_variant import ModelVariant
    from omnia_infer.catalog.offer.backend_resolver import BackendResolver
    from omnia_infer.devices.machine import Environment


class NoVariantForMode(Exception):
    """No engine serves a model in a mode here (D6: a model/mode pair, never an engine name).
    ``catalog`` never imports ``services.failures`` (§3.2's own layer order); a caller in
    ``services`` catches this and raises :class:`~omnia_infer.services.failures.ModeUnsupported`
    with the same ``model_id``/``mode``, its own ``reason_code="no_build"``."""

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
