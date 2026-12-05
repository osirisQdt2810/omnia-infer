"""The GGUF models a managed install offers, pinned by repository commit, size and SHA-256, and
which one to recommend for a machine.

Each mode has its own order of preference; the recommended model is the first one that fits the
memory the mode has to spare. The orders are planning choices until a measured evaluation sets
them (every entry's licence is checked before it is added).
"""

from __future__ import annotations

import dataclasses
from typing import Mapping, Optional, Sequence

from omnia_infer.managed.pins.asset import PinnedAsset

MODES = ("cpu", "gpu")


@dataclasses.dataclass(frozen=True)
class ModelPin:
    """One downloadable model, and what it takes to run."""

    #: What clients call it, and its llama.cpp alias.
    id: str
    repo: str
    commit: str
    file: str
    size: int
    sha256: str
    licence: str
    #: Memory it needs to run with the managed context size: weights, KV cache, buffers.
    needs_mib: int
    #: Extra ``llama-server`` arguments it always runs with.
    server_args: tuple[str, ...] = ()

    @property
    def asset(self) -> PinnedAsset:
        return PinnedAsset(f"https://huggingface.co/{self.repo}/resolve/{self.commit}/{self.file}",
                           self.size, self.sha256)

    @property
    def size_mb(self) -> int:
        return round(self.size / 1_000_000)


#: Every model a managed install may fetch.
PINNED_MODELS: tuple[ModelPin, ...] = (
    ModelPin(
        id="qwen3-1.7b-q4_k_m", repo="unsloth/Qwen3-1.7B-GGUF",
        commit="d7f544eead698dbd1f15126ef60b45a1e1933222", file="Qwen3-1.7B-Q4_K_M.gguf",
        size=1107409472, sha256="b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        licence="Apache-2.0", needs_mib=1700,
        # A hybrid thinking model: short answers want the thinking off (the pinned llama.cpp's
        # own switch; it reads --chat-template-kwargs enable_thinking as deprecated).
        server_args=("--reasoning", "off")),
    ModelPin(
        id="qwen3-4b-instruct-2507-q4_k_m", repo="unsloth/Qwen3-4B-Instruct-2507-GGUF",
        commit="a06e946bb6b655725eafa393f4a9745d460374c9",
        file="Qwen3-4B-Instruct-2507-Q4_K_M.gguf", size=2497281120,
        sha256="3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
        licence="Apache-2.0", needs_mib=3300),
)

#: Per mode, the models in the order they are recommended. A CPU answers faster with the small
#: model; a GPU has the speed for the larger one.
PREFERENCE: Mapping[str, tuple[str, ...]] = {
    "cpu": ("qwen3-1.7b-q4_k_m", "qwen3-4b-instruct-2507-q4_k_m"),
    "gpu": ("qwen3-4b-instruct-2507-q4_k_m", "qwen3-1.7b-q4_k_m"),
}


class ModelCatalog:
    """The pinned models, and the choice of one for a mode and a memory budget."""

    def __init__(self, models: Sequence[ModelPin] = PINNED_MODELS,
                 preference: Mapping[str, Sequence[str]] = PREFERENCE) -> None:
        self._models = {m.id: m for m in models}
        self._preference = {mode: tuple(ids) for mode, ids in preference.items()}

    def get(self, model_id: str) -> ModelPin:
        try:
            return self._models[model_id]
        except KeyError:
            raise KeyError(f"no pinned model {model_id!r}; known: "
                           f"{', '.join(sorted(self._models))}") from None

    def models(self) -> list[ModelPin]:
        return list(self._models.values())

    def for_mode(self, mode: str) -> list[ModelPin]:
        """The models offered in ``mode``, most preferred first."""
        return [self._models[i] for i in self._preference.get(mode, ())]

    def recommended(self, mode: str, budget_mib: Optional[int]) -> Optional[ModelPin]:
        """The first preferred model that fits ``budget_mib``.

        An unknown budget, or one nothing fits, gets the smallest model: something to start
        with, which the listing marks as not fitting where it does not.
        """
        offered = self.for_mode(mode)
        if not offered:
            return None
        if budget_mib:
            for model in offered:
                if model.needs_mib <= budget_mib:
                    return model
        return min(offered, key=lambda m: m.needs_mib)

    def listing(self, mode: str, budget_mib: Optional[int]) -> list[dict]:
        """The report's ``recommended_models[mode]``."""
        chosen = self.recommended(mode, budget_mib)
        return [{"id": m.id, "size_mb": m.size_mb, "needs_mib": m.needs_mib,
                 # None: the memory to spare is not known (a Vulkan GPU's, say).
                 "fits": m.needs_mib <= budget_mib if budget_mib else None,
                 "licence": m.licence,
                 "recommended": m is chosen} for m in self.for_mode(mode)]
