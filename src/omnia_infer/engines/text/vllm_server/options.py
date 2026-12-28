"""``VllmServerOptions``: what a person may set for a model that vLLM's own server runs."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class VllmServerOptions:
    #: The weights' folder, or a Hugging Face repository vLLM fetches itself (§7).
    model: str
    #: The share of the device's memory the server may take.
    gpu_memory_utilization: float = 0.9
    max_model_len: int = 4096
    extra_args: tuple[str, ...] = ()
    #: Set for a catalog model, never by hand: its files are here, so nothing asks the hub.
    offline: bool = False
