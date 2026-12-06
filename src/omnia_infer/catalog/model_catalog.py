"""``ModelCatalog``: every pinned model, by id or alias (ADR-010), by kind."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

from omnia_infer_client.schemas.common import Kind

from omnia_infer.catalog.model_spec import ModelSpec


class ModelCatalog:
    def __init__(self, models: Optional[Sequence[ModelSpec]] = None) -> None:
        if models is None:
            from omnia_infer.catalog.entries.embedding_models import EMBEDDING_MODELS
            from omnia_infer.catalog.entries.image_models import IMAGE_MODELS
            from omnia_infer.catalog.entries.speech_models import SPEECH_MODELS
            from omnia_infer.catalog.entries.text_models import TEXT_MODELS
            from omnia_infer.catalog.entries.tts_models import TTS_MODELS

            models = (*TEXT_MODELS, *SPEECH_MODELS, *TTS_MODELS, *EMBEDDING_MODELS, *IMAGE_MODELS)
        self._by_id: Mapping[str, ModelSpec] = {m.id: m for m in models}
        self._by_alias: Mapping[str, ModelSpec] = {alias: m for m in models for alias in
                                                   m.aliases}

    def get(self, model_id: str) -> ModelSpec:
        try:
            return self._by_id[model_id]
        except KeyError:
            pass
        try:
            return self._by_alias[model_id]
        except KeyError:
            raise KeyError(f"no pinned model {model_id!r}; known: "
                          f"{', '.join(sorted(self._by_id)) or 'none'}") from None

    def models(self) -> list[ModelSpec]:
        return list(self._by_id.values())

    def of_kind(self, kind: Kind) -> list[ModelSpec]:
        return [m for m in self._by_id.values() if m.kind == kind]
