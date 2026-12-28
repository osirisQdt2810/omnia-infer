"""Generated from ``deploy/deps/manifest.toml`` by ``omnia-infer deps generate``: do not edit
(D39). llama.cpp's release archives (``[[binary]]``).

    BINARIES   id -> BinaryRequirement
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from omnia_infer.engines.builds.requirements import BinaryRequirement

BINARIES: Mapping[str, BinaryRequirement] = MappingProxyType({
    "llamacpp-linux-x86_64":
        BinaryRequirement(
            "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
            "llama-b12977-bin-ubuntu-x64.tar.gz",
            "59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b",
            23770604,
            "llama-b12977/llama-server"),
    "llamacpp-linux-x86_64-cuda":
        BinaryRequirement(
            "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
            "llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "894a5a682bf6dd95782b2f3225da8eb042ec99dc1d934b0d6d8ac1088a2b9ef9",
            229754183,
            "llama-b12977/llama-server"),
    "llamacpp-linux-x86_64-vulkan":
        BinaryRequirement(
            "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
            "llama-b12977-bin-ubuntu-vulkan-x64.tar.gz",
            "0c594d3959fc30b3bec61f7a6a488552bc78d97f3793ebd9e96400a4c168381a",
            36505403,
            "llama-b12977/llama-server"),
    "llamacpp-macos-arm64":
        BinaryRequirement(
            "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
            "llama-b12977-bin-macos-arm64.tar.gz",
            "3eca6041c3a4e1a42c56136c34b88c55f5dc52028b8947f3e688548de1d7b1c9",
            17066377,
            "llama-b12977/llama-server"),
    "llamacpp-windows-x86_64":
        BinaryRequirement(
            "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
            "llama-b12977-bin-win-cpu-x64.zip",
            "1c61e1b217253870cd32b1f8b066c8d9873776b30a3f26720f33468361dd78f8",
            25598865,
            "llama-server.exe"),
    "llamacpp-windows-x86_64-cuda":
        BinaryRequirement(
            "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
            "llama-b12977-bin-win-cuda-12.4-x64.zip",
            "0a95aeee1a1289fb88b982f40885d9a404a5d924d127c8f8b75e6242a24a9591",
            375547503,
            "llama-server.exe"),
    "llamacpp-windows-x86_64-vulkan":
        BinaryRequirement(
            "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
            "llama-b12977-bin-win-vulkan-x64.zip",
            "7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f",
            38599391,
            "llama-server.exe"),
})
