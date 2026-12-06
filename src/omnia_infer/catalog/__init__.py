"""What may be downloaded: the pinned models and their value types.

    model_spec.py      ModelSpec + ModeFit — §2.5: one model as the learner knows it
    model_variant.py   ModelVariant: one way to serve it (engine, platforms, modes, assets)
    voice_spec.py       VoiceSpec: one TTS voice, its language, gender, pinned assets
    model_catalog.py   ModelCatalog: get (ids + aliases) / of_kind / ordered
    pinned_asset.py     PinnedAsset (unchanged: URL, size, SHA-256)
    offer/              what THIS server offers, from the catalog
    entries/            data only: tuples of ModelSpec

A leaf-ish layer: depends on ``environment`` and ``engines`` (``offer.backend_resolver`` asks an
engine's ``support()``), never the reverse.
"""

from omnia_infer.catalog.model_catalog import ModelCatalog
from omnia_infer.catalog.model_spec import ModelSpec
from omnia_infer.catalog.model_variant import ModeFit, ModelVariant
from omnia_infer.catalog.pinned_asset import PinnedAsset
from omnia_infer.catalog.voice_spec import VoiceSpec

__all__ = ["ModeFit", "ModelCatalog", "ModelSpec", "ModelVariant", "PinnedAsset", "VoiceSpec"]
