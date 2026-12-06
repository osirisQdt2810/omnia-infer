"""``VoiceSpec``: one TTS voice — its language, gender, and (for a per-voice download) its own
pinned assets."""

from __future__ import annotations

import dataclasses

from omnia_infer.catalog.pinned_asset import PinnedAsset


@dataclasses.dataclass(frozen=True)
class VoiceSpec:
    id: str
    name: str = ""
    language: str = ""
    gender: str = ""
    #: Set for a voice fetched on its own (Kokoro's per-voice ``.pt``); empty when the voice is
    #: already inside the model's own assets (Piper, viet-tts).
    assets: tuple[PinnedAsset, ...] = ()
