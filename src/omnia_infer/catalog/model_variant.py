"""``ModelVariant``: one engine's way of serving a catalog model (§2.5)."""

from __future__ import annotations

import dataclasses
from types import MappingProxyType
from typing import Any, Mapping

from omnia_infer_client.schemas.common import Mode

from omnia_infer.catalog.pinned_asset import PinnedAsset
from omnia_infer.devices.machine import PlatformPattern


@dataclasses.dataclass(frozen=True)
class ModeFit:
    needs_mib: int
    viable: bool = True
    speed_hint: str = ""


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
    ctx_size: int = 0
    #: Fixed engine options this variant always runs with — a vLLM/diffusers model's real HF
    #: repo id (``assets`` is empty for those: huggingface_hub fetches and verifies it itself),
    #: never the catalog id a learner sees (D6). ``WorkerPoolFactory`` layers the weights path
    #: it resolves (a pinned asset's engine) or a device's own options (GPU layers, an operator
    #: binary) over this, never the other way — a fixed option here always wins.
    options: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def size(self) -> int:
        return sum(asset.size for asset in self.assets)

    @property
    def size_mib(self) -> int:
        return round(self.size / 1_000_000)

    def needs(self, mode: Mode) -> ModeFit:
        return self.fit[mode]
