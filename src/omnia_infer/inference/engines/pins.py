"""Generated from ``deploy/deps/manifest.toml`` by ``omnia-infer deps generate``: do not edit
(D39). The engines' pins: llama.cpp's archives (``[[binary]]``), the shared
CUDA libraries (upstream ``[[wheel]]`` rows), the python-build-standalone builds
(``[[python]]``), our own wheels by the engine they are installed into (enabled ``[[wheel]]``
rows of origin ``ours``), the native gateway worker's binaries and our other artifacts
(``[[artifact]]``, 1.1), the release kits they ship in (``[[bundle]]``) and the source
tarballs (``[[source]]``).

    BINARIES        id -> BinaryRequirement
    GPU_LIBS        id -> GpuLibsRequirement
    PYTHON_BUILDS   (major, minor) -> (full version, {target triple: (url, size, sha256)})
    BUNDLES         id -> PinnedBundle, one platform's release kit
    GATEWAY_WORKER  platform (<os>-<arch>) -> BundleMember
    EXTENSIONS      engine -> its ExtensionRequirements, by id
    ARTIFACTS       id -> (url, size, sha256), every other [[artifact]]
    SOURCES         id -> (url, size, sha256)
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from omnia_infer.inference.engines.requirements import (
    BinaryRequirement,
    BundleMember,
    ExtensionRequirement,
    GpuLibsRequirement,
    PinnedBundle,
)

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

GPU_LIBS: Mapping[str, GpuLibsRequirement] = MappingProxyType({
    "cublas-linux-x86_64":
        GpuLibsRequirement(
            "12.8",
            "https://files.pythonhosted.org/packages/dc/61/"
            "e24b560ab2e2eaeb3c839129175fb330dfcfc29e5203196e5541a4c44682/"
            "nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl",
            "8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142",
            594346921),
    "cublas-windows-x86_64":
        GpuLibsRequirement(
            "12.8",
            "https://files.pythonhosted.org/packages/70/61/"
            "7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd58f817f3d0f642df20c3/"
            "nvidia_cublas_cu12-12.8.4.1-py3-none-win_amd64.whl",
            "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af",
            567544208),
})

PYTHON_BUILDS: Mapping[tuple[int, int], tuple[str, Mapping[str, tuple[str, int, str]]]] = (
    MappingProxyType({
        (3, 12): ("3.12.16", MappingProxyType({
            "aarch64-apple-darwin": (
                "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
                "cpython-3.12.16%2B20261201-aarch64-apple-darwin-install_only.tar.gz",
                25406868, "0e261d16dc690890b864c7e4895dd353b2b90d53177822ad3c16c5949e1417c2"),
            "aarch64-unknown-linux-gnu": (
                "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
                "cpython-3.12.16%2B20261201-aarch64-unknown-linux-gnu-install_only.tar.gz",
                53297029, "e1ce94941e27f99e4cdbabdfe5e82d05a35b76afbae977b8531d4afcd35b2566"),
            "x86_64-apple-darwin": (
                "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
                "cpython-3.12.16%2B20261201-x86_64-apple-darwin-install_only.tar.gz",
                25125251, "5f511089f588c511ed3c26bbbc1de5047dcbead229d2a715160f4dd159c0180e"),
            "x86_64-pc-windows-msvc": (
                "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
                "cpython-3.12.16%2B20261201-x86_64-pc-windows-msvc-install_only.tar.gz",
                47528372, "67d952ecde2c1e0b8d1ccc2912944e44399a7b6d67e5d23184d63c8ae6e8f4fa"),
            "x86_64-unknown-linux-gnu": (
                "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
                "cpython-3.12.16%2B20261201-x86_64-unknown-linux-gnu-install_only.tar.gz",
                68214832, "ed82eead6b80ced86c75b6c7ecaa204e2dc4cb5b780eea0475f68414595afe55"),
        })),
        (3, 13): ("3.13.18", MappingProxyType({
            "aarch64-apple-darwin": (
                "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
                "cpython-3.13.18%2B20261201-aarch64-apple-darwin-install_only.tar.gz",
                25660261, "2b0c3a141c5af9ea19383ecfc42fd52158e9ef74cfdaf5a18050534436bf27b1"),
            "aarch64-unknown-linux-gnu": (
                "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
                "cpython-3.13.18%2B20261201-aarch64-unknown-linux-gnu-install_only.tar.gz",
                59088217, "2607b2f0e8ba0147d54cd84ae1f046d5acaadf3f0450322fac9e03b35e87d283"),
            "x86_64-apple-darwin": (
                "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
                "cpython-3.13.18%2B20261201-x86_64-apple-darwin-install_only.tar.gz",
                25390122, "2ed9f2af4634f6bf424ef4b0f931a8df5fca11c5f2bf102f1663b7c10dc5b423"),
            "x86_64-pc-windows-msvc": (
                "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
                "cpython-3.13.18%2B20261201-x86_64-pc-windows-msvc-install_only.tar.gz",
                48616498, "f8d22ea1ca7274e0f48910911c0082b5b0562b1dd254d1aafa56887a2b4eee10"),
            "x86_64-unknown-linux-gnu": (
                "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
                "cpython-3.13.18%2B20261201-x86_64-unknown-linux-gnu-install_only.tar.gz",
                77344379, "74476ed07c13f985dec8d55715c71154c1b2e88c9bcd0ef3c3ed39e8e14fef0c"),
        })),
    })
)

BUNDLES: Mapping[str, PinnedBundle] = MappingProxyType({
    "omnia-infer-1.1.1-linux-x86_64":
        PinnedBundle(
            "1.1.1",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.1.1/"
            "omnia-infer-1.1.1-linux-x86_64.zip"),
    "omnia-infer-1.1.1-macos-arm64":
        PinnedBundle(
            "1.1.1",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.1.1/"
            "omnia-infer-1.1.1-macos-arm64.zip"),
    "omnia-infer-1.1.1-windows-x86_64":
        PinnedBundle(
            "1.1.1",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.1.1/"
            "omnia-infer-1.1.1-windows-x86_64.zip"),
})

GATEWAY_WORKER: Mapping[str, BundleMember] = MappingProxyType({
    "linux-x86_64":
        BundleMember(
            BUNDLES["omnia-infer-1.1.1-linux-x86_64"],
            "bin/gateway-worker-1.1.1-linux-amd64",
            "a5c5e85ea96ecdf09a0b9ae1e00178ee4439fe49982145d18597f97a37489e7f",
            11501742),
    "macos-arm64":
        BundleMember(
            BUNDLES["omnia-infer-1.1.1-macos-arm64"],
            "bin/gateway-worker-1.1.1-darwin-arm64",
            "79e86f0566bafef48c7628165cbbc2cc27ae7fd1c4fe8dc7de85d17105e20e2a",
            10996130),
    "windows-x86_64":
        BundleMember(
            BUNDLES["omnia-infer-1.1.1-windows-x86_64"],
            "bin/gateway-worker-1.1.1-windows-amd64.exe",
            "0b753c204a6f9bfdcca9916c0aa643ee3d606baa64fb9f5ae97b4ed3db4b7e7d",
            11663872),
})

EXTENSIONS: Mapping[str, tuple[ExtensionRequirement, ...]] = MappingProxyType({
    "mlx": (
        ExtensionRequirement("omnia-ext-mlx",
            BundleMember(
                BUNDLES["omnia-infer-1.1.1-macos-arm64"],
                "wheels/omnia_ext_mlx-1.1.0-py3-none-any.whl",
                "e86c0f129b368b5666ad660ad576b751bc418ddfa26364789eae2a028de1a38e",
                25165)),
        ExtensionRequirement("omnia-kernels",
            BundleMember(
                BUNDLES["omnia-infer-1.1.1-macos-arm64"],
                "wheels/omnia_kernels-1.1.0-py3-none-any.whl",
                "29f4acb5af7f1e184bca5e8ca2b0b530b458b46bebd420d46b988a6b81e9d21e",
                67107)),
    ),
})

ARTIFACTS: Mapping[str, tuple[str, int, str]] = MappingProxyType({
})

SOURCES: Mapping[str, tuple[str, int, str]] = MappingProxyType({
})
