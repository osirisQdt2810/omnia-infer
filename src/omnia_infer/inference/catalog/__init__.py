"""Layer 2: what may be downloaded, and what this server offers. Imports only ``core``,
``devices`` and ``inference.engines`` (``offer.backend_resolver`` asks an engine's
``support()``), never the reverse.

    models.py   ModelCatalog, ModelSpec, ModelVariant, ModeFit, VoiceSpec, PinnedAsset
    entries/    data only: one tuple of ModelSpec per kind
    offer/      what THIS server offers, from the catalog
"""

from omnia_infer.inference.catalog.models import (
    ModeFit,
    ModelCatalog,
    ModelSpec,
    ModelVariant,
    PinnedAsset,
    VoiceSpec,
)

__all__ = ["ModeFit", "ModelCatalog", "ModelSpec", "ModelVariant", "PinnedAsset", "VoiceSpec"]
