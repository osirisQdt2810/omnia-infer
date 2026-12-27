"""What a vLLM model may set."""

from __future__ import annotations

import dataclasses
import math

#: What a launch leaves free on its device beyond vLLM's own share, unless configured: the CUDA
#: context, and whatever another process allocates between the probe's reading and vLLM's own
#: check.
MARGIN_GIB = 2.0


@dataclasses.dataclass(frozen=True)
class VllmOptions:
    #: A catalog pick's local weights directory (``catalog_options``, below) or a hand config's
    #: own HF repo id (self-fetched by vLLM, unmanaged, §7).
    model: str
    #: vLLM PREALLOCATES this share of the card; keep headroom on a shared GPU.
    gpu_memory_utilization: float = 0.9
    max_model_len: int = 4096
    extra_args: tuple[str, ...] = ()
    #: Set only by ``WorkerPoolFactory`` for a catalog pick, never by hand (``catalog_options``):
    #: ``model`` is already the weights ``FetchWeightsStep`` wrote, so the worker is forced
    #: offline instead of re-resolving it through the hub on every launch.
    offline: bool = False
    #: What a launch leaves free beyond vLLM's share (``[engines.vllm] memory_margin_gib``).
    memory_margin_gib: float = MARGIN_GIB
    #: GiB of the weights kept in system RAM (``--cpu-offload-gb``); set by placement's bounded
    #: offload, 0 otherwise.
    cpu_offload_gb: float = 0.0
    #: Publish its prefix cache's KV events and report cached prompt tokens, for precise
    #: routing (D25): off unless ``[engines.vllm] kv_events = true`` (or the model's own
    #: options), and then only for a model that may run more than one replica.
    kv_events: bool = False
    #: GiB of system RAM for a CPU tier of its KV cache (vLLM's native offloading,
    #: ``--kv-offloading-size``); 0: none. The launch says it as ``host_mib``.
    kv_cpu_gib: float = 0.0
    #: With ``kv_events``: the routing process tokenises this model's prompts itself, with its
    #: own tokenizer and template (D31; the ``[kv]`` extra); False leaves it to the engine's
    #: ``/tokenize`` (0.18's way). The launch is the same either way.
    local_tokenizer: bool = True

    def __post_init__(self) -> None:
        if self.kv_cpu_gib < 0:
            raise ValueError(f"kv_cpu_gib must be 0 or more, not {self.kv_cpu_gib}")
        if self.memory_margin_gib < 0:
            raise ValueError(f"memory_margin_gib must be 0 or more, not {self.memory_margin_gib}")

    @property
    def margin_mib(self) -> int:
        return math.ceil(self.memory_margin_gib * 1024)
