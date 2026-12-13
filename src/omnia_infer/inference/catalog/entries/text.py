"""Text models: GGUF via llama.cpp, moved from 0.5's ``managed/pins/models/text_models.py``;
their files are the manifest's ``[[weights]]`` rows (``WEIGHTS``, D39). Where a model also has
a vLLM variant (D6), the catalog lists llama.cpp first (being proven); an operator may flip it
with ``[backends]`` (§2.5)."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.devices.machine import PlatformPattern
from omnia_infer.inference.catalog.entries.weights import WEIGHTS
from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant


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
            server_args=("--reasoning", "off"), options={"layers": 28}),),
    ),
    ModelSpec(
        id="qwen3-4b-instruct-2507-q4_k_m", kind=Kind.TEXT, name="Qwen3 4B Instruct",
        licence="Apache-2.0", family="Qwen3 Instruct", size_label="4B",
        variants=(ModelVariant(
            engine="llamacpp", modes=(Mode.CPU, Mode.GPU),
            assets=WEIGHTS["qwen3-4b-instruct-2507-q4_k_m/gguf"],
            fit=_both(3900), ctx_size=8192, options={"layers": 36}),),
    ),
    ModelSpec(
        id="gemma-4-26b-a4b-it", kind=Kind.TEXT, name="Gemma 4 26B A4B", licence="Apache-2.0",
        family="Gemma 4",
        variants=(ModelVariant(
            engine="llamacpp", modes=(Mode.CPU, Mode.GPU),
            assets=WEIGHTS["gemma-4-26b-a4b-it/gguf"],
            fit={Mode.CPU: ModeFit(18500, viable=False), Mode.GPU: ModeFit(19000)},
            server_args=("-fa", "on", "--jinja", "--reasoning-budget", "0"),
            ctx_size=16384, parallel=2),),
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
            fit={Mode.GPU: ModeFit(15000)}, context_length=32768),),
    ),
)
