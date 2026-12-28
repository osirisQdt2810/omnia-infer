"""The catalog's vocabulary, and the catalog itself: every pinned model, by id or alias, by kind.

    PinnedAsset   a file to download, pinned by its URL, size and SHA-256
    VoiceSpec     one TTS voice: its language, gender, and (per-voice download) its own assets
    ModeFit       what a variant needs in one mode, and whether it is worth offering there
    ModelCost     what one token costs a text variant: the share of its weights read, its KV
    ModelVariant  one engine's way of serving a catalog model (§2.5)
    ModelSpec     one model as the learner knows it — no engine here (D6)
    ModelCatalog  get (ids + aliases, ADR-010) / of_kind / models
"""

from __future__ import annotations

import dataclasses
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.library.catalog.retired import RETIRED

if TYPE_CHECKING:
    from pathlib import Path


@dataclasses.dataclass(frozen=True)
class PinnedAsset:
    url: str
    size: int
    sha256: str
    #: Where it goes inside its model's folder; "" for a file that is the model itself.
    path: str = ""

    @classmethod
    def huggingface(cls, repo: str, revision: str, path: str, size: int, sha256: str, *,
                    folder: str = "") -> "PinnedAsset":
        """``repo``'s ``path`` at ``revision``, written to ``<folder>/<path>`` in its model's
        folder (``folder`` keeps one variant's files apart from another's)."""
        return cls(f"https://huggingface.co/{repo}/resolve/{revision}/{path}", size, sha256,
                   f"{folder}/{path}" if folder else path)

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[-1]

    def sized_in(self, folder: "Path") -> bool:
        """Whether its own file is in ``folder`` at its pinned size: a cheap ``stat()``, never
        a hash (a ``.part`` left by a cancelled fetch is another filename, so it never counts)."""
        try:
            return (folder / (self.path or self.name)).stat().st_size == self.size
        except OSError:
            return False


@dataclasses.dataclass(frozen=True)
class VoiceSpec:
    id: str
    name: str = ""
    language: str = ""
    gender: str = ""
    #: Set for a voice fetched on its own (Kokoro's per-voice ``.pt``); empty when the voice is
    #: already inside the model's own assets (Piper, VieNeu-TTS).
    assets: tuple[PinnedAsset, ...] = ()


@dataclasses.dataclass(frozen=True)
class ModeFit:
    needs_mib: int
    #: Whether it is worth offering in this mode. Since 1.1 the PRIOR only for a kind with no
    #: speed estimate (speech, voices, images, embeddings) and a variant with no ``cost``: a
    #: text variant's is computed from its estimated speed here (D40).
    viable: bool = True
    speed_hint: str = ""


@dataclasses.dataclass(frozen=True)
class ModelCost:
    """What one decoded token costs a text variant (D40): the bytes a roofline estimate reads.

    Every weight is read once a token by a dense model; a mixture of experts reads only its
    active share. The KV bytes are a token's keys and values over every layer, at f16
    (``layers x kv_heads x head_dim x 2 x 2``), read again for each token of the context."""

    #: The share of the weights one token reads: 1.0 dense; a mixture of experts' active over
    #: total parameters.
    active_fraction: float = 1.0
    kv_bytes_per_token: int = 0
    #: Parameters one token computes with, in billions (a prompt's FLOPs: 2 per parameter).
    active_params_b: float = 0.0


@dataclasses.dataclass(frozen=True)
class ModelVariant:
    #: The registry name of the engine that serves this variant (D6: never shown to a learner).
    engine: str
    modes: tuple[Mode, ...]
    platforms: tuple[PlatformPattern, ...] = (PlatformPattern.ANY,)
    #: GGUF for llama.cpp, AWQ for vLLM, MLX weights, Whisper's several files, a voice's pair...
    assets: tuple[PinnedAsset, ...] = ()
    fit: Mapping[Mode, ModeFit] = dataclasses.field(default_factory=lambda: MappingProxyType({}))
    server_args: tuple[str, ...] = ()
    #: A text model's context size for the whole server process (llama.cpp's ``-c``).
    ctx_size: int = 0
    #: Requests a text model serves at once (llama.cpp's ``-np``); 0 for the engine's default.
    parallel: int = 0
    #: The context the model was trained on, where its weights do not say so themselves (a GGUF
    #: does: ``<arch>.context_length``); 0 when not recorded.
    context_length: int = 0
    #: Fixed engine options this variant always runs with — a vLLM/diffusers model's real HF
    #: repo id (``assets`` is empty for those: huggingface_hub fetches and verifies it itself),
    #: never the catalog id a learner sees (D6). ``ReplicaPoolFactory`` layers the weights path
    #: it resolves (a pinned asset's engine) or a device's own options (GPU layers, an operator
    #: binary) over this, never the other way — a fixed option here always wins.
    options: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    #: A text variant's cost per token (1.1, D40); None: no speed estimate, ``fit.viable``
    #: decides.
    cost: Optional[ModelCost] = None
    #: Ops from ``kernels/`` this variant runs through its engine's extension (D41): the
    #: extension's wheels are in the engine's install plan, and the launch names them.
    extensions: tuple[str, ...] = ()
    #: Their options, one table per op of :attr:`extensions` (``{"qmv4": {"impl":
    #: "metal_v1"}}``, in the spirit of vLLM's ``--additional-config``): each optimisation
    #: reads only its own table; an unknown key is warned about where it runs.
    additional_config: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def size(self) -> int:
        return sum(asset.size for asset in self.assets)

    @property
    def size_mib(self) -> int:
        return round(self.size / 1_000_000)

    def needs(self, mode: Mode) -> ModeFit:
        return self.fit[mode]


#: Every capability a model may declare (``ModelSpec.capabilities``).
CAPABILITIES = ("prompt", "word_timestamps", "phonemes", "score", "stream")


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
    #: The models a learner sees as one, differing only by size: "Qwen3 Instruct", "Whisper".
    family: str = ""
    #: This model's size within its family ("1.7B", "small.en"); "" when it is alone in it.
    size_label: str = ""
    #: What a request to it can use (1.2, D46), from :data:`CAPABILITIES`: ``prompt`` (a
    #: transcription's ``prompt`` biases what it hears), ``word_timestamps`` (its words carry
    #: times), ``phonemes`` (it hears sounds, not words, and takes a ``reference_text``),
    #: ``score`` (1.3: ``POST /v1/audio/score`` scores candidate transcripts against a clip; a
    #: phoneme model by the candidates' phonemes, 1.4), ``stream`` (1.5, D50: ``WebSocket
    #: /v1/audio/stream`` transcribes it live).
    capabilities: tuple[str, ...] = ()
    #: The spoken languages a ``stream`` model transcribes live (ISO 639-1; 1.5).
    stream_languages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        unknown = sorted(set(self.capabilities) - set(CAPABILITIES))
        if unknown:
            raise ValueError(f"{self.id}: unknown capabilities {', '.join(unknown)}")
        if self.stream_languages and "stream" not in self.capabilities:
            raise ValueError(f"{self.id}: stream_languages without the 'stream' capability")


class ModelCatalog:
    def __init__(self, models: Optional[Sequence[ModelSpec]] = None) -> None:
        if models is None:
            from omnia_infer.library.catalog.entries.audio.stt import SPEECH_MODELS
            from omnia_infer.library.catalog.entries.audio.tts import TTS_MODELS
            from omnia_infer.library.catalog.entries.audio.vad import VAD_MODELS
            from omnia_infer.library.catalog.entries.language.embeddings import EMBEDDING_MODELS
            from omnia_infer.library.catalog.entries.language.text import TEXT_MODELS
            from omnia_infer.library.catalog.entries.vision.image import IMAGE_MODELS
            from omnia_infer.library.catalog.entries.vision.ocr import OCR_MODELS

            models = (*TEXT_MODELS, *SPEECH_MODELS, *TTS_MODELS, *EMBEDDING_MODELS, *IMAGE_MODELS,
                      *OCR_MODELS, *VAD_MODELS)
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
            raise KeyError(RETIRED.get(model_id) or f"no pinned model {model_id!r}; known: "
                          f"{', '.join(sorted(self._by_id)) or 'none'}") from None

    def models(self) -> list[ModelSpec]:
        return list(self._by_id.values())

    def of_kind(self, kind: Kind) -> list[ModelSpec]:
        return [m for m in self._by_id.values() if m.kind == kind]
