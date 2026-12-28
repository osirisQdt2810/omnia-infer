"""Generated from ``deploy/deps/manifest.toml`` by ``omnia-infer deps generate``: do not edit
(D39). The native gateway worker's binaries (``[[artifact]]``, 1.1) and the release kits they
ship in (``[[bundle]]``).

    BUNDLES         id -> PinnedBundle, one platform's release kit
    GATEWAY_WORKER  platform (<os>-<arch>) -> BundleMember
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from omnia_infer.gateway.workers.go.release_kit import BundleMember, PinnedBundle

BUNDLES: Mapping[str, PinnedBundle] = MappingProxyType({
    "omnia-infer-1.8.0-linux-x86_64":
        PinnedBundle(
            "1.8.0",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.8.0/"
            "omnia-infer-1.8.0-linux-x86_64.zip"),
    "omnia-infer-1.8.0-macos-arm64":
        PinnedBundle(
            "1.8.0",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.8.0/"
            "omnia-infer-1.8.0-macos-arm64.zip"),
    "omnia-infer-1.8.0-windows-x86_64":
        PinnedBundle(
            "1.8.0",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.8.0/"
            "omnia-infer-1.8.0-windows-x86_64.zip"),
})

GATEWAY_WORKER: Mapping[str, BundleMember] = MappingProxyType({
    "linux-x86_64":
        BundleMember(
            BUNDLES["omnia-infer-1.8.0-linux-x86_64"],
            "bin/gateway-worker-1.8.0-linux-amd64",
            "424320944504300caa773b15b37161a0a7081eef22abc4a12734734e80a88eda",
            11664205),
    "macos-arm64":
        BundleMember(
            BUNDLES["omnia-infer-1.8.0-macos-arm64"],
            "bin/gateway-worker-1.8.0-darwin-arm64",
            "65cead9a01787b6cf182a4fa55e54d9918ebf03b1881e4b3ccdc8e10deb7add5",
            11145106),
    "windows-x86_64":
        BundleMember(
            BUNDLES["omnia-infer-1.8.0-windows-x86_64"],
            "bin/gateway-worker-1.8.0-windows-amd64.exe",
            "0b7231a67e6775e0778598b576c102ad76dc5fd5e7f7d44e69a6b5dfa5560fd8",
            11825664),
})
