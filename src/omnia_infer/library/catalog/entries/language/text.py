"""Text models: GGUF via llama.cpp, moved from 0.5's ``managed/pins/models/text_models.py``;
their files are the manifest's ``[[weights]]`` rows (``WEIGHTS``, D39). Where a model also has
a vLLM variant (D6), the catalog lists llama.cpp first (being proven); an operator may flip it
with ``[backends]`` (§2.5).

Each variant's ``cost`` (D40) is read from the model's own ``config.json`` at the revision its
weights are pinned to: the KV bytes a token are ``num_hidden_layers x num_key_value_heads x
head_dim x 2 (K, V) x 2 (f16)``; a mixture of experts' active share is its model card's active
over total parameters."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.library.catalog.entries.weights import WEIGHTS
from omnia_infer.library.catalog.models import ModeFit, ModelCost, ModelSpec, ModelVariant


def _both(needs_mib: int) -> dict:
    return {Mode.CPU: ModeFit(needs_mib), Mode.GPU: ModeFit(needs_mib)}


TEXT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="qwen3-1.7b-q4_k_m", kind=Kind.TEXT, name="Qwen3 1.7B Instruct",
        licence="Apache-2.0", family="Qwen3 Instruct", size_label="1.7B",
        variants=(ModelVariant(
            engine="llamacpp", modes=(Mode.CPU, Mode.GPU),
            assets=WEIGHTS["qwen3-1.7b-q4_k_m/gguf"],
            # 28 layers x 8 KV heads x 128 x 2 (K, V) x 2 bytes = 112 KiB a token: 896 MiB@8192.
            fit=_both(2300), ctx_size=8192,
            server_args=("--reasoning", "off"), options={"layers": 28},
            cost=ModelCost(kv_bytes_per_token=28 * 8 * 128 * 4, active_params_b=1.7)),),
    ),
    ModelSpec(
        id="qwen3-4b-instruct-2507-q4_k_m", kind=Kind.TEXT, name="Qwen3 4B Instruct",
        licence="Apache-2.0", family="Qwen3 Instruct", size_label="4B",
        # A Mac's GPU, by measurement (D42, architecture section 6.5, "Mac engines measured"):
        # vllm-metal answers one stream fastest (1.11x MLX, 1.52x llama.cpp, the median of
        # three rounds) and serves 2.9x llama.cpp's total at 8 streams; llama.cpp next, the
        # robust fallback (a Mac before macOS 15; slots bound its memory); MLX last, chosen with
        # [backends] (unbounded batching took 11 GB and failed half of 16 streams). Elsewhere
        # llama.cpp alone has a build.
        variants=(
            # vllm-metal on MLX's own files: continuous batching on the Mac. Its KV cache is
            # sized, 1.5 GiB (about 10,900 tokens: one 8,192-token window and more), or one
            # whole window and 2% when an operator's ctx_size asks for more (served shorter
            # where that is beyond the machine's budget); fit is what it held at 16 streams
            # (4.7 GB, its two processes).
            ModelVariant(
                engine="vllm_metal", modes=(Mode.GPU,),
                platforms=(PlatformPattern("macos", "arm64", "metal"),),
                assets=WEIGHTS["qwen3-4b-instruct-2507-q4_k_m/mlx"],
                fit={Mode.GPU: ModeFit(4800)}, ctx_size=8192,
                options={"kv_cache_gib": 1.5, "kv_bytes_per_token": 36 * 8 * 128 * 4},
                cost=ModelCost(kv_bytes_per_token=36 * 8 * 128 * 4, active_params_b=4.0)),
            ModelVariant(
                engine="llamacpp", modes=(Mode.CPU, Mode.GPU),
                assets=WEIGHTS["qwen3-4b-instruct-2507-q4_k_m/gguf"],
                fit=_both(3900), ctx_size=8192, options={"layers": 36},
                # 36 layers x 8 KV heads x 128 x 2 x 2 bytes.
                cost=ModelCost(kv_bytes_per_token=36 * 8 * 128 * 4, active_params_b=4.0)),
            # MLX's 4-bit export, its decode step on the mlx extension's fused ops (D41,
            # architecture section 6.12, "Fused decode"): 1.05-1.06x the stock decode rate on an
            # M4, prompts unchanged; a batch of streams runs stock.
            ModelVariant(
                engine="mlx", modes=(Mode.GPU,),
                platforms=(PlatformPattern("macos", "arm64", "metal"),),
                assets=WEIGHTS["qwen3-4b-instruct-2507-q4_k_m/mlx"],
                fit={Mode.GPU: ModeFit(3900)},
                extensions=("qkv4", "qkrope", "qmvadd4", "qmlp4"),
                additional_config={"qwen3.fused_decode": {}},
                cost=ModelCost(kv_bytes_per_token=36 * 8 * 128 * 4, active_params_b=4.0))),
    ),
    ModelSpec(
        id="gemma-4-26b-a4b-it", kind=Kind.TEXT, name="Gemma 4 26B A4B", licence="Apache-2.0",
        family="Gemma 4",
        variants=(ModelVariant(
            engine="llamacpp", modes=(Mode.CPU, Mode.GPU),
            assets=WEIGHTS["gemma-4-26b-a4b-it/gguf"],
            # Its CPU mode is offered where this machine is fast enough (D40): about 2.6 GB a
            # token, not its 17 GB, as a mixture of experts.
            fit={Mode.CPU: ModeFit(18500), Mode.GPU: ModeFit(19000)},
            server_args=("-fa", "on", "--jinja", "--reasoning-budget", "0"),
            ctx_size=16384, parallel=2,
            # 3.8B of 25.2B parameters active (8 of 128 experts and the shared one). KV: 25
            # sliding layers x 8 heads x 256, and 5 global layers x 2 heads x 512, x 2 x 2.
            cost=ModelCost(active_fraction=3.8 / 25.2,
                           kv_bytes_per_token=(25 * 8 * 256 + 5 * 2 * 512) * 4,
                           active_params_b=3.8)),),
    ),
    ModelSpec(
        id="qwen2.5-14b-instruct", kind=Kind.TEXT, name="Qwen2.5 14B Instruct (AWQ)",
        licence="Apache-2.0", family="Qwen2.5 Instruct",
        # vLLM's only, Linux CUDA only (D6, §2.4): no_build everywhere else. §6: verify on
        # a real GPU host before this ships.
        variants=(ModelVariant(
            engine="vllm", modes=(Mode.GPU,), platforms=(PlatformPattern("linux", "x86_64",
                                                                        "cuda"),),
            assets=WEIGHTS["qwen2.5-14b-instruct/awq"],
            # config.json's max_position_embeddings (no GGUF header to read it from).
            fit={Mode.GPU: ModeFit(15000)}, context_length=32768,
            # 48 layers x 8 KV heads x 128 (5120 / 40 heads) x 2 x 2 bytes.
            cost=ModelCost(kv_bytes_per_token=48 * 8 * 128 * 4, active_params_b=14.7)),),
    ),
)
