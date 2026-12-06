"""``ModelSpec``: one model as the learner knows it — no engine here (D6)."""

from __future__ import annotations

import dataclasses

from omnia_infer_client.schemas.common import Kind

from omnia_infer.catalog.model_variant import ModelVariant
from omnia_infer.catalog.voice_spec import VoiceSpec


@dataclasses.dataclass(frozen=True, eq=False)
class ModelSpec:
    #: What clients send as ``model``: "whisper-small.en", "kokoro-82m".
    id: str
    kind: Kind
    name: str
    licence: str
    #: Ways to serve it, in the catalog's preferred order (§2.5's ``BackendResolver``).
    variants: tuple[ModelVariant, ...]
    #: "en" / "multilingual" / "vi"; "" for a text model.
    language: str = ""
    #: TTS only.
    voices: tuple[VoiceSpec, ...] = ()
    #: Older ids still accepted (ADR-010).
    aliases: tuple[str, ...] = ()
