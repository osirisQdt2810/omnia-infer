"""The text models a managed install may fetch: GGUF files llama.cpp serves.

Each is pinned to one repository commit, its exact size and its SHA-256 (from the Hugging Face
API), and its licence was checked before it was added. ``needs_mib`` is the memory it takes with
its own context size (``ctx_size``): weights, KV cache (f16) and compute buffers.

Each request may use 8192 tokens at least, which a prompt carrying a few pages of context needs
(Omnia's assistant sends about 3,000): the Qwen models run llama.cpp's automatic slots on one
shared KV cache, so one request may use all of it; Gemma runs two slots, so it gets twice that.
"""

from __future__ import annotations

from typing import Mapping

from omnia_infer.managed.pins.asset import PinnedAsset
from omnia_infer.managed.pins.models.model_pin import ModeFit, ModelPin


def _gguf(repo: str, commit: str, file: str, size: int, sha256: str) -> tuple[PinnedAsset, ...]:
    return (PinnedAsset.huggingface(repo, commit, file, size, sha256),)


def _both(needs_mib: int) -> Mapping[str, ModeFit]:
    """The same memory on the CPU and on a GPU, viable on both."""
    return {"cpu": ModeFit(needs_mib), "gpu": ModeFit(needs_mib)}


TEXT_MODELS: tuple[ModelPin, ...] = (
    ModelPin(
        id="qwen3-1.7b-q4_k_m", kind="text", engine="llamacpp", licence="Apache-2.0",
        assets=_gguf("unsloth/Qwen3-1.7B-GGUF", "d7f544eead698dbd1f15126ef60b45a1e1933222",
                     "Qwen3-1.7B-Q4_K_M.gguf", 1107409472,
                     "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"),
        # 28 layers x 8 KV heads x 128 x 2 (K, V) x 2 bytes = 112 KiB a token: 896 MiB at 8192.
        fit=_both(2300), ctx_size=8192,
        # A hybrid thinking model: short answers want the thinking off (the pinned llama.cpp's
        # own switch; it reads --chat-template-kwargs enable_thinking as deprecated).
        server_args=("--reasoning", "off")),
    ModelPin(
        id="qwen3-4b-instruct-2507-q4_k_m", kind="text", engine="llamacpp",
        licence="Apache-2.0",
        assets=_gguf("unsloth/Qwen3-4B-Instruct-2507-GGUF",
                     "a06e946bb6b655725eafa393f4a9745d460374c9",
                     "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2497281120,
                     "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
        # 36 layers x 8 KV heads x 128 x 2 x 2 bytes = 144 KiB a token: 1152 MiB at 8192.
        fit=_both(3900), ctx_size=8192),
    ModelPin(
        # A mixture of experts: about 4B of its 26B parameters work on each token, so a GPU with
        # the room runs it fast; on a CPU it crawls, so it is never recommended there.
        id="gemma-4-26b-a4b-it", kind="text", engine="llamacpp", licence="Apache-2.0",
        assets=_gguf("unsloth/gemma-4-26B-A4B-it-GGUF",
                     "c099eb48e663fd284577b04978a94ffccb261841",
                     "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", 16947541728,
                     "f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f"),
        # ~17.5 GB measured with every expert on a 24 GB card at 16384 tokens.
        fit={"cpu": ModeFit(18500, viable=False), "gpu": ModeFit(19000)},
        # Every expert on the card: two slots of 8192 tokens, flash attention, its own chat
        # template, and no thinking before a short answer.
        server_args=("-np", "2", "-fa", "on", "--jinja", "--reasoning-budget", "0"),
        ctx_size=16384),
)

#: Per mode, the text models in the order they are recommended. A CPU answers faster with the
#: small model; a GPU has the speed for the larger ones.
TEXT_PREFERENCE: Mapping[tuple[str, str], tuple[str, ...]] = {
    ("text", "cpu"): ("qwen3-1.7b-q4_k_m", "qwen3-4b-instruct-2507-q4_k_m"),
    ("text", "gpu"): ("gemma-4-26b-a4b-it", "qwen3-4b-instruct-2507-q4_k_m",
                      "qwen3-1.7b-q4_k_m"),
}

#: What 0.3's ``recommended_models`` recommended from, per mode, in its order: kept for 0.3
#: clients, which may fetch the recommended model unasked.
LEGACY_PREFERENCE: Mapping[str, tuple[str, ...]] = {
    "cpu": ("qwen3-1.7b-q4_k_m", "qwen3-4b-instruct-2507-q4_k_m"),
    "gpu": ("qwen3-4b-instruct-2507-q4_k_m", "qwen3-1.7b-q4_k_m"),
}
