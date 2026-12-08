"""Text models: GGUF via llama.cpp, moved byte for byte from 0.5's ``managed/pins/models/
text_models.py``. Where a model also has a vLLM variant (D6), the catalog lists llama.cpp
first (being proven); an operator may flip it with ``[backends]`` (§2.5)."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.devices.machine import PlatformPattern
from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant, PinnedAsset


def _gguf(repo: str, commit: str, file: str, size: int, sha256: str) -> PinnedAsset:
    return PinnedAsset.huggingface(repo, commit, file, size, sha256)


def _both(needs_mib: int) -> dict:
    return {Mode.CPU: ModeFit(needs_mib), Mode.GPU: ModeFit(needs_mib)}


#: Qwen/Qwen2.5-14B-Instruct-AWQ, pinned at its current HEAD commit (§7: read from the HF API,
#: not invented): the configs, tokenizer files and every safetensors shard vLLM loads — the same
#: treatment a GGUF single file gets, only many files instead of one.
_QWEN_AWQ_REVISION = "539535859b135b0244c91f3e59816150c8056698"
_QWEN_AWQ_FILES: tuple[tuple[str, int, str], ...] = (
    ("config.json", 841, "0c174aa8d52f5dec4c2e0d4b3ec4b1ff261d16bb80b58f03c1c06528e6ed6640"),
    ("generation_config.json", 243,
    "9df8ac8558514924f3481a609f1e5590ab4416efc600b12ad805155d79581c59"),
    ("merges.txt", 1671839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
    ("model.safetensors.index.json", 107402,
    "ffa9ad9dba1428d7e924ab03ab51b28865ddfad58b60f4d3d786f4f811a723cc"),
    ("model-00001-of-00003.safetensors", 3988804408,
    "4e874dc3b1febb5b22fe74a8793066ae430d90cdbc51765d0a4eb44a82a1fbbd"),
    ("model-00002-of-00003.safetensors", 3968309440,
    "b3b25da74cc854cdc726956f8152f1dda8519c7bb7d4724ac12c1312463e61c8"),
    ("model-00003-of-00003.safetensors", 2023056736,
    "25b97bf28033ed4560387293ce76bd3dc55a22882fea005a10c137b6478dae85"),
    ("tokenizer.json", 7031645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
    ("tokenizer_config.json", 7305,
    "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"),
    ("vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
)


TEXT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="qwen3-1.7b-q4_k_m", kind=Kind.TEXT, name="Qwen3 1.7B Instruct",
        licence="Apache-2.0", family="Qwen3 Instruct", size_label="1.7B",
        variants=(ModelVariant(
            engine="llamacpp", modes=(Mode.CPU, Mode.GPU),
            assets=(_gguf("unsloth/Qwen3-1.7B-GGUF", "d7f544eead698dbd1f15126ef60b45a1e1933222",
                          "Qwen3-1.7B-Q4_K_M.gguf", 1107409472,
                          "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"),),
            # 28 layers x 8 KV heads x 128 x 2 (K, V) x 2 bytes = 112 KiB a token: 896 MiB@8192.
            fit=_both(2300), ctx_size=8192,
            server_args=("--reasoning", "off"), options={"layers": 28}),),
    ),
    ModelSpec(
        id="qwen3-4b-instruct-2507-q4_k_m", kind=Kind.TEXT, name="Qwen3 4B Instruct",
        licence="Apache-2.0", family="Qwen3 Instruct", size_label="4B",
        variants=(ModelVariant(
            engine="llamacpp", modes=(Mode.CPU, Mode.GPU),
            assets=(_gguf("unsloth/Qwen3-4B-Instruct-2507-GGUF",
                          "a06e946bb6b655725eafa393f4a9745d460374c9",
                          "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2497281120,
                          "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),),
            fit=_both(3900), ctx_size=8192, options={"layers": 36}),),
    ),
    ModelSpec(
        id="gemma-4-26b-a4b-it", kind=Kind.TEXT, name="Gemma 4 26B A4B", licence="Apache-2.0",
        family="Gemma 4",
        variants=(ModelVariant(
            engine="llamacpp", modes=(Mode.CPU, Mode.GPU),
            assets=(_gguf("unsloth/gemma-4-26B-A4B-it-GGUF",
                          "c099eb48e663fd284577b04978a94ffccb261841",
                          "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", 16947541728,
                          "f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f"),),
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
            assets=tuple(PinnedAsset.huggingface("Qwen/Qwen2.5-14B-Instruct-AWQ",
                                                _QWEN_AWQ_REVISION, path, size, sha256)
                        for path, size, sha256 in _QWEN_AWQ_FILES),
            # config.json's max_position_embeddings (no GGUF header to read it from).
            fit={Mode.GPU: ModeFit(15000)}, context_length=32768),),
    ),
)
