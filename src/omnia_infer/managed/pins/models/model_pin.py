"""One downloadable model (:class:`ModelPin`), and what it takes in each mode."""

from __future__ import annotations

import dataclasses
from typing import Mapping, Optional

from omnia_infer.managed.pins.asset import PinnedAsset


@dataclasses.dataclass(frozen=True)
class ModeFit:
    """What a model takes in one mode."""

    #: Memory it needs to run there: RAM on the CPU, the device's memory on a GPU.
    needs_mib: int
    #: False: it runs there, but too slowly to recommend.
    viable: bool = True


@dataclasses.dataclass(frozen=True)
class ModeBudget:
    """The memory one kind of model has to spare in one mode, and where it runs there."""

    #: ``cpu`` or ``gpu``: a speech model in GPU mode runs on the CPU off CUDA.
    runs_on: str
    #: None when it cannot be known (a Vulkan GPU says nothing about its memory).
    mib: Optional[int]


@dataclasses.dataclass(frozen=True, eq=False)
class ModelPin:
    """One downloadable model, and what it takes to run in each mode."""

    #: What clients send as ``model``, and its engine's alias.
    id: str
    #: ``text`` or ``stt``.
    kind: str
    #: The engine that serves it: ``llamacpp`` or ``faster_whisper``.
    engine: str
    licence: str
    #: Every file of the model: one GGUF, or a Whisper model's several.
    assets: tuple[PinnedAsset, ...]
    #: Per place it runs (``cpu``, ``gpu``), what it takes there.
    fit: Mapping[str, ModeFit]
    #: ``en`` for an English-only model, ``multilingual``; "" for a text model.
    language: str = ""
    #: Extra ``llama-server`` arguments it always runs with.
    server_args: tuple[str, ...] = ()
    #: The context a text model is served with, in tokens, every slot's together (llama.cpp's
    #: ``-c``): with ``-np N`` each request gets a 1/N share, without it one request may use it
    #: all. ``fit`` counts its KV cache. 0 for a model that has none (speech).
    ctx_size: int = 0

    @property
    def size(self) -> int:
        """Bytes it downloads."""
        return sum(asset.size for asset in self.assets)

    @property
    def size_mb(self) -> int:
        return round(self.size / 1_000_000)

    def needs(self, runs_on: str) -> ModeFit:
        """What it takes on ``runs_on`` (``cpu`` or ``gpu``)."""
        return self.fit[runs_on]
