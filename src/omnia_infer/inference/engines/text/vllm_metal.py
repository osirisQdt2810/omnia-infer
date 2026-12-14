"""vllm-metal: vLLM on Apple silicon, through the vLLM project's Metal plugin (D42) — the GPU of
an arm64 Mac only, on macOS 15 or later (its wheels' own floor: an older Mac gets
``unsupported_host``, and ``[backends]`` falls through to the next engine).

Upstream vLLM brings the API server, the scheduler and the paged block manager; mlx-lm brings the
model's layers; vllm-metal brings the paged attention kernels. It loads MLX's own 4-bit exports,
so a catalog variant shares the MLX variant's weights (one download for both). What it adds over
``mlx_lm.server`` is continuous batching: the gateway admits up to ``--max-num-seqs`` at once,
exactly as for vLLM on Linux (0.10).

It is :class:`~omnia_infer.inference.engines.text.vllm.VllmEngine` minus what only CUDA has: no
KV events (it publishes none in 1.1), no CPU tier of the KV cache, no offloaded weights, no fp8
KV cache. The Mac has one pool of memory for every model, so its KV cache is sized, not shared
out: ``--kv-cache-memory-bytes`` is ``kv_cache_gib`` (the catalog variant's own, else
:data:`KV_CACHE_GIB`), or one whole window when that is more (``kv_bytes_per_token``, the
variant's, times ``--max-model-len``: vLLM refuses to start a cache smaller than one request's
window, and an operator's ``[context] ctx_size`` may ask for one). A launch holds the weights
plus that: what the variant's ``fit`` declares, adjusted by :meth:`VllmMetalEngine.kv_cache_mib`
for a larger window, and what placement counts (D19). ``--gpu-memory-utilization`` stays
vllm-metal's own ceiling check over Metal's working set, never a share it preallocates.

Holds: ``VllmMetalOptions``, ``VllmMetalEngine``.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, ClassVar, Optional

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.errors import ConfigError
from omnia_infer.devices.machine import MacOsAtLeast, PlatformPattern
from omnia_infer.inference.engines.base import register_engine
from omnia_infer.inference.engines.launch import WorkerLaunch
from omnia_infer.inference.engines.platform_build import PlatformBuild
from omnia_infer.inference.engines.requirements import (
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)
from omnia_infer.inference.engines.text.vllm import VllmEngine

if TYPE_CHECKING:
    from omnia_infer.core.home.tables import ContextSettings
    from omnia_infer.devices import Device
    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.engines.launch import EngineEnv, ServedModel

#: Its lock is resolved for exactly this interpreter (vllm-metal's own default, 3.12).
_PYTHON_RANGE = PythonRequirement((3, 12), (3, 13))
#: The KV cache's size unless the model's options say: about 7,300 tokens of Qwen3 4B.
KV_CACHE_GIB = 1.0
#: ``--max-num-seqs`` unless ``parallel`` or its arguments say: a Mac serves a few people at
#: most, and a KV cache of a GiB or two holds no more than this many requests of any length.
DEFAULT_MAX_NUM_SEQS = 16


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "vllm_metal", env.platform.os, env.platform.arch, env.platform.accelerator,
        download_mib=520)))


@dataclasses.dataclass(frozen=True)
class VllmMetalOptions:
    #: A catalog pick's local weights folder (``weights_options``), or a hand config's own HF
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


@register_engine("vllm_metal")
class VllmMetalEngine(VllmEngine):
    label: ClassVar[str] = "vLLM (Metal)"
    Options = VllmMetalOptions
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.GPU, _plan, PlatformPattern("macos", "arm64", "metal"),
                      needs=(MacOsAtLeast("15.0"),)),
    )
    publishes_kv_events: ClassVar[bool] = False
    default_max_num_seqs: ClassVar[int] = DEFAULT_MAX_NUM_SEQS

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        # ``python -m``, never the ``vllm`` console script (its shebang names the staging venv).
        argv = (str(env.python), "-m", "vllm.entrypoints.cli.main", "serve", options.model,
                "--host", "127.0.0.1", "--port", str(port), "--served-model-name", model.id,
                "--max-model-len", str(self.context_tokens(model)),
                "--max-num-seqs", str(self.sequence_limit(model)),
                "--gpu-memory-utilization", str(options.gpu_memory_utilization),
                "--kv-cache-memory-bytes", str(self.kv_cache_bytes(model)),
                *model.server_args, *options.extra_args)
        # Its KV commit probe makes 512 MiB resident at start and refuses the explicit budget if
        # the Mac compresses or pages anything meanwhile: on a desktop where other programs run,
        # that refused one start in three in testing. The budget is already placed (D19).
        launch_env = {"VLLM_METAL_KV_COMMIT_PROBE": "0"}
        if options.offline:
            launch_env["HF_HUB_CACHE"] = str(env.model_cache / "huggingface" / "hub")
            launch_env["HF_HUB_OFFLINE"] = "1"
            launch_env["TRANSFORMERS_OFFLINE"] = "1"
        return WorkerLaunch(argv=argv, env=launch_env)

    def kv_cache_bytes(self, model: "ServedModel") -> int:
        """``--kv-cache-memory-bytes``: ``kv_cache_gib``, or one whole window when larger."""
        options = self.check_options(model)
        return max(options.kv_cache_bytes, options.kv_bytes_per_token * self.context_tokens(model))

    def kv_cache_mib(self, model: "ServedModel") -> Optional[int]:
        """Its KV cache as it launches; None without ``kv_bytes_per_token`` (placement keeps the
        catalog's figure)."""
        if not self.check_options(model).kv_bytes_per_token:
            return None
        return math.ceil(self.kv_cache_bytes(model) / 1024 ** 2)

    def can_offload(self, model: "ServedModel") -> bool:
        return False

    def _apply_context(self, model: "ServedModel", settings: "ContextSettings") -> "ServedModel":
        if settings.kv_cache_type and settings.kv_cache_type != "f16":
            raise ConfigError(f'[context."{model.id}"] kv_cache_type {settings.kv_cache_type!r} '
                              "has no vllm-metal equivalent: use f16")
        return self._laid_over(model, settings)

    def weights_options(self, weights_dir, variant) -> dict:
        """A catalog pick's folder: MLX's export sits in a folder of the model's own (``mlx/``),
        shared with the MLX variant."""
        assets = getattr(variant, "assets", ())
        if not assets:
            return {}
        return {"model": str(weights_dir / PurePosixPath(assets[0].path).parent),
                "offline": True}
