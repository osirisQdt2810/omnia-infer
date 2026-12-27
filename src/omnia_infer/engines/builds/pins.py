"""Generated from ``deploy/deps/manifest.toml`` by ``omnia-infer deps generate``: do not edit
(D39). What several engines are built with: the shared CUDA libraries (upstream
``[[wheel]]`` rows), the python-build-standalone builds (``[[python]]``), our other
artifacts (``[[artifact]]``) and the source tarballs (``[[source]]``).

    GPU_LIBS        id -> GpuLibsRequirement
    PYTHON_BUILDS   (major, minor) -> (full version, {target triple: (url, size, sha256)})
    ARTIFACTS       id -> (url, size, sha256), every other [[artifact]]
    SOURCES         id -> (url, size, sha256)
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from omnia_infer.engines.builds.requirements import GpuLibsRequirement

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

ARTIFACTS: Mapping[str, tuple[str, int, str]] = MappingProxyType({
})

SOURCES: Mapping[str, tuple[str, int, str]] = MappingProxyType({
})
