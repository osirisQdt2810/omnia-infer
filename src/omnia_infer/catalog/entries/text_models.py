"""Text models: GGUF via llama.cpp, moved byte for byte from 0.5's ``managed/pins/models/
text_models.py``. Where a model also has a vLLM variant (D6), the catalog lists llama.cpp
first (being proven); an operator may flip it with ``[backends]`` (§2.5)."""

from __future__ import annotations

from omnia_infer_client.schemas.common import Kind, Mode

from omnia_infer.catalog.model_spec import ModelSpec
from omnia_infer.catalog.model_variant import ModeFit, ModelVariant
from omnia_infer.catalog.pinned_asset import PinnedAsset
from omnia_infer.environment import PlatformPattern


def _gguf(repo: str, commit: str, file: str, size: int, sha256: str) -> PinnedAsset:
    return PinnedAsset.huggingface(repo, commit, file, size, sha256)


def _both(needs_mib: int) -> dict:
    return {Mode.CPU: ModeFit(needs_mib), Mode.GPU: ModeFit(needs_mib)}


TEXT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="qwen3-1.7b-q4_k_m", kind=Kind.TEXT, name="Qwen3 1.7B Instruct",
        licence="Apache-2.0",
        variants=(ModelVariant(
            engine="llamacpp", modes=(Mode.CPU, Mode.GPU),
            assets=(_gguf("unsloth/Qwen3-1.7B-GGUF", "d7f544eead698dbd1f15126ef60b45a1e1933222",
                          "Qwen3-1.7B-Q4_K_M.gguf", 1107409472,
                          "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"),),
            # 28 layers x 8 KV heads x 128 x 2 (K, V) x 2 bytes = 112 KiB a token: 896 MiB@8192.
            fit=_both(2300), ctx_size=8192,
            server_args=("--reasoning", "off")),),
    ),
    ModelSpec(
        id="qwen3-4b-instruct-2507-q4_k_m", kind=Kind.TEXT, name="Qwen3 4B Instruct",
        licence="Apache-2.0",
        variants=(ModelVariant(
            engine="llamacpp", modes=(Mode.CPU, Mode.GPU),
            assets=(_gguf("unsloth/Qwen3-4B-Instruct-2507-GGUF",
                          "a06e946bb6b655725eafa393f4a9745d460374c9",
                          "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2497281120,
                          "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),),
            fit=_both(3900), ctx_size=8192),),
    ),
    ModelSpec(
        id="gemma-4-26b-a4b-it", kind=Kind.TEXT, name="Gemma 4 26B A4B", licence="Apache-2.0",
        variants=(ModelVariant(
            engine="llamacpp", modes=(Mode.CPU, Mode.GPU),
            assets=(_gguf("unsloth/gemma-4-26B-A4B-it-GGUF",
                          "c099eb48e663fd284577b04978a94ffccb261841",
                          "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", 16947541728,
                          "f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f"),),
            fit={Mode.CPU: ModeFit(18500, viable=False), Mode.GPU: ModeFit(19000)},
            server_args=("-np", "2", "-fa", "on", "--jinja", "--reasoning-budget", "0"),
            ctx_size=16384),),
    ),
    ModelSpec(
        id="qwen2.5-14b-instruct", kind=Kind.TEXT, name="Qwen2.5 14B Instruct (AWQ)",
        licence="Apache-2.0",
        # vLLM's only, Linux CUDA only (D6, §2.4): no_build everywhere else. Unlike a GGUF
        # single file, an HF-repo model (today's GPU-host hand config: "Qwen/Qwen2.5-14B-
        # Instruct-AWQ") is a snapshot of many files that vLLM/huggingface_hub fetches and
        # verifies itself; it carries no PinnedAsset here (nothing for PinnedFetch to do), so
        # its download size is informational only. §6: verify on a real GPU host before this ships.
        variants=(ModelVariant(
            engine="vllm", modes=(Mode.GPU,), platforms=(PlatformPattern("linux", "x86_64",
                                                                        "cuda"),),
            fit={Mode.GPU: ModeFit(15000)},
            options={"model": "Qwen/Qwen2.5-14B-Instruct-AWQ"}),),
    ),
)

#: 0.4/0.5's own ids, read unchanged (Omnia stores them).
LEGACY_IDS: tuple[str, ...] = tuple(m.id for m in TEXT_MODELS)
