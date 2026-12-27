"""What may be downloaded, and what this server offers (``offer.backend_resolver`` asks an
engine's ``support()``).

    models.py   ModelCatalog, ModelSpec, ModelVariant, ModeFit, VoiceSpec, PinnedAsset
    retired.py  RETIRED: what an older version had, and what to use now
    entries/    data only: one tuple of ModelSpec per kind
    offer/      what THIS server offers, from the catalog
"""

from omnia_infer.library.catalog.models import (
    ModeFit,
    ModelCatalog,
    ModelSpec,
    ModelVariant,
    PinnedAsset,
    VoiceSpec,
)

__all__ = ["ModeFit", "ModelCatalog", "ModelSpec", "ModelVariant", "PinnedAsset", "VoiceSpec"]
