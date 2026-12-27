"""What a diffusers model may set (``DiffusersOptions``), and what its worker is told besides
(``DiffusersSetup``)."""

from __future__ import annotations

import dataclasses
from typing import Optional


@dataclasses.dataclass(frozen=True)
class DiffusersOptions:
    #: The folder a catalog model was fetched into (``weights_options``), or what a person wrote:
    #: a folder, or a Hugging Face repository ("stabilityai/sdxl-turbo") diffusers fetches itself.
    model: str
    #: SDXL-Turbo and FLUX-schnell are distilled to a handful of steps; a full SDXL wants ~30.
    steps: int = 4
    #: How closely a picture follows its prompt. Unset: not at all for a model distilled to at
    #: most 4 steps, which was trained without; 5 for a full one.
    guidance: Optional[float] = None
    #: Its parts wait in the computer's memory and visit the card for their step (CUDA, ROCm):
    #: ~4 GiB held on the card instead of ~9.5, at a few seconds an image. A card that others use
    #: too is worth more than those seconds; whoever has one for themselves turns it off.
    cpu_offload: bool = True
    #: Set for a catalog model, never by hand: its files are here, so nothing asks the hub.
    offline: bool = False


@dataclasses.dataclass(frozen=True)
class DiffusersSetup(DiffusersOptions):
    #: What it runs on: "nvidia", "rocm", "apple" or "cpu".
    device: str = "nvidia"
