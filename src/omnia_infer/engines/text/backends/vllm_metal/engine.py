"""vllm-metal: vLLM on Apple silicon, through the vLLM project's Metal plugin (D42) — the GPU of
an arm64 Mac only, on macOS 15 or later (its wheels' own floor: an older Mac gets
``unsupported_host``, and ``[backends]`` falls through to the next engine).

Upstream vLLM brings the API server, the scheduler and the paged block manager; mlx-lm brings the
model's layers; vllm-metal brings the paged attention kernels. It loads MLX's own 4-bit exports,
so a catalog variant shares the MLX variant's weights (one download for both). What it adds over
``mlx_lm.server`` is continuous batching: the gateway admits up to ``--max-num-seqs`` at once,
exactly as for vLLM on Linux (0.10).

It is :class:`~omnia_infer.engines.text.backends.vllm.engine.VllmEngine` minus what only CUDA has:
no KV events (it publishes none in 1.1), no CPU tier of the KV cache, no offloaded weights, no fp8
KV cache. The Mac has one pool of memory for every model, so its KV cache is sized, not shared
out: ``--kv-cache-memory-bytes`` is ``kv_cache_gib`` (the catalog variant's own, else
:data:`KV_CACHE_GIB`), or one whole window when that is more (vLLM refuses to start a cache
smaller than one request's window, and an operator's ``[context] ctx_size`` may ask for one). A
window is counted as vLLM counts it, in whole blocks of :data:`KV_BLOCK_TOKENS` tokens
(``kv_bytes_per_token``, the variant's, a token), plus the null block its pool holds back, plus
:data:`KV_HEADROOM_PCT` percent: a cache of exactly ``kv_bytes_per_token x --max-model-len`` was
refused at 32768 tokens (1.1.0). A launch holds the weights plus that: what the variant's ``fit``
declares, adjusted by :meth:`VllmMetalEngine.kv_cache_mib` for a larger window, and what placement
counts (D19); where that is beyond the machine's budget, :meth:`VllmMetalEngine.fitted` lowers
``--max-model-len`` to the window that fits rather than start a server that cannot.
``--gpu-memory-utilization`` stays vllm-metal's own ceiling check over Metal's working set, never
a share it preallocates.

Holds: ``VllmMetalOptions``, ``VllmMetalEngine``.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, ClassVar, Optional

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.devices.compatibility.checks import MacOsAtLeast
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.builds.requirements import (
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)
from omnia_infer.engines.text.backends.vllm.engine import VllmEngine

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.core.home.tables import ContextSettings

#: Its lock is resolved for exactly this interpreter (vllm-metal's own default, 3.12).
_PYTHON_RANGE = PythonRequirement((3, 12), (3, 13))
#: The KV cache's size unless the model's options say: about 7,300 tokens of Qwen3 4B.
KV_CACHE_GIB = 1.0
#: vllm-metal's KV block (``MetalBackend.PREFERRED_BLOCK_SIZE``): vLLM counts a window in these.
KV_BLOCK_TOKENS = 16
#: Headroom over one window's blocks and the null block, in percent of them: room for what vLLM
#: or vllm-metal round up beyond the blocks themselves.
KV_HEADROOM_PCT = 2
#: ``--max-num-seqs`` unless ``parallel`` or its arguments say: a Mac serves a few people at
#: most, and a KV cache of a GiB or two holds no more than this many requests of any length.
DEFAULT_MAX_NUM_SEQS = 16


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "vllm_metal", env.platform.os, env.platform.arch, env.platform.accelerator,
        download_mib=520)))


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


@register_engine("vllm_metal")
class VllmMetalEngine(VllmEngine):
    label: ClassVar[str] = "vLLM (Metal)"
    Options = VllmMetalOptions
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.GPU, _plan, PlatformPattern("macos", "arm64", "metal"),
                      needs=(MacOsAtLeast("15.0"),)),
    )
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
        return max(options.kv_cache_bytes,
                   self.window_bytes(options.kv_bytes_per_token, self.context_tokens(model)))

    @staticmethod
    def window_blocks(tokens: int) -> int:
        """The KV blocks one ``tokens``-token window needs: its own whole blocks, the null block
        vLLM holds back, and :data:`KV_HEADROOM_PCT` percent more, rounded up."""
        blocks = -(-tokens // KV_BLOCK_TOKENS) + 1
        return -(-blocks * (100 + KV_HEADROOM_PCT) // 100)

    @classmethod
    def window_bytes(cls, per_token: int, tokens: int) -> int:
        """What vLLM starts with for one ``tokens``-token window at ``per_token`` bytes a token
        (0 for an unknown ``per_token``)."""
        return cls.window_blocks(tokens) * KV_BLOCK_TOKENS * per_token

    @classmethod
    def window_fitting(cls, per_token: int, room: int) -> int:
        """The longest window, in whole blocks, whose :meth:`window_bytes` is at most ``room``
        bytes; 0 when not even one block fits."""
        if per_token <= 0:
            return 0
        blocks = room // (KV_BLOCK_TOKENS * per_token) * 100 // (100 + KV_HEADROOM_PCT)
        tokens = max(0, blocks - 1) * KV_BLOCK_TOKENS
        while tokens and cls.window_bytes(per_token, tokens) > room:
            tokens -= KV_BLOCK_TOKENS
        return tokens

    def fitted(self, model: "ServedModel", budget_mib: int) -> "ServedModel":
        """``model`` with ``--max-model-len`` lowered to the longest window whose launch fits in
        ``budget_mib``, and its ``required_mib`` to match; unchanged where it already fits, or
        where no window would (the fixed ``kv_cache_gib`` and the weights alone are beyond it,
        and placement says so)."""
        kv_mib = self.kv_cache_mib(model)
        if kv_mib is None or model.required_mib <= budget_mib:
            return model
        weights_mib = model.required_mib - kv_mib
        per_token = self.check_options(model).kv_bytes_per_token
        tokens = self.window_fitting(per_token, (budget_mib - weights_mib) * 1024 ** 2)
        if not tokens:
            return model
        shrunk = dataclasses.replace(model, ctx_size=tokens)
        shrunk_kv_mib = self.kv_cache_mib(shrunk) or 0
        if weights_mib + shrunk_kv_mib > budget_mib:
            return model
        return dataclasses.replace(shrunk, required_mib=weights_mib + shrunk_kv_mib)

    def kv_cache_mib(self, model: "ServedModel") -> Optional[int]:
        """Its KV cache as it launches; None without ``kv_bytes_per_token`` (placement keeps the
        catalog's figure)."""
        if not self.check_options(model).kv_bytes_per_token:
            return None
        return math.ceil(self.kv_cache_bytes(model) / 1024 ** 2)

    def can_offload(self, model: "ServedModel") -> bool:
        return False

    def publishes_kv_events(self, model: "ServedModel") -> bool:
        return False

    def unused_context(self, settings: "ContextSettings") -> tuple[str, ...]:
        """ctx_size and parallel; its KV cache is always f16, so another kv_cache_type (one meant
        for llama.cpp or vLLM) is not used."""
        return ("kv_cache_type",) if settings.kv_cache_type not in ("", "f16") else ()

    def catalog_options(self, variant, mode, weights_dir) -> dict:
        """A catalog pick's folder: MLX's export sits in a folder of the model's own (``mlx/``),
        shared with the MLX variant."""
        assets = getattr(variant, "assets", ())
        if not assets:
            return {}
        return {"model": str(weights_dir / PurePosixPath(assets[0].path).parent),
                "offline": True}
