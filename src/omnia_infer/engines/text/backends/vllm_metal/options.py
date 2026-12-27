"""What a vLLM model on a Mac may set."""

from __future__ import annotations

import dataclasses

#: The KV cache's size unless the model's options say: about 7,300 tokens of Qwen3 4B.
KV_CACHE_GIB = 1.0


@dataclasses.dataclass(frozen=True)
class VllmMetalOptions:
    #: A catalog pick's local weights folder (``catalog_options``), or a hand config's own HF
    #: repo id (self-fetched, unmanaged, §7).
    model: str
    #: vllm-metal's ceiling over Metal's recommended working set: it refuses to start when the
    #: weights and the KV cache need more than this share of it.
    gpu_memory_utilization: float = 0.9
    max_model_len: int = 4096
    #: GiB of the KV cache (``--kv-cache-memory-bytes``), unless one window needs more.
    kv_cache_gib: float = KV_CACHE_GIB
    #: What one token takes in its KV cache, keys and values (the catalog's, from the model's
    #: shape); 0: unknown, and ``kv_cache_gib`` alone sizes it.
    kv_bytes_per_token: int = 0
    extra_args: tuple[str, ...] = ()
    #: Set only for a catalog pick, never by hand (as vLLM's own ``offline``).
    offline: bool = False

    def __post_init__(self) -> None:
        if self.kv_cache_gib <= 0:
            raise ValueError(f"kv_cache_gib must be above 0, not {self.kv_cache_gib}")
        if self.kv_bytes_per_token < 0:
            raise ValueError(f"kv_bytes_per_token must be 0 or more, not "
                             f"{self.kv_bytes_per_token}")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be above 0 and at most 1, not "
                             f"{self.gpu_memory_utilization}")

    @property
    def kv_cache_bytes(self) -> int:
        return int(self.kv_cache_gib * 1024 ** 3)
