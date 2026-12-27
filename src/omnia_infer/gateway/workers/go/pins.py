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
    "omnia-infer-1.7.2-linux-x86_64":
        PinnedBundle(
            "1.7.2",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.7.2/"
            "omnia-infer-1.7.2-linux-x86_64.zip"),
    "omnia-infer-1.7.2-macos-arm64":
        PinnedBundle(
            "1.7.2",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.7.2/"
            "omnia-infer-1.7.2-macos-arm64.zip"),
    "omnia-infer-1.7.2-windows-x86_64":
        PinnedBundle(
            "1.7.2",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.7.2/"
            "omnia-infer-1.7.2-windows-x86_64.zip"),
})

GATEWAY_WORKER: Mapping[str, BundleMember] = MappingProxyType({
    "linux-x86_64":
        BundleMember(
            BUNDLES["omnia-infer-1.7.2-linux-x86_64"],
            "bin/gateway-worker-1.7.2-linux-amd64",
            "19a56edc3b6ea783ed0d892a7f0b0fd7594d15f833e685a30b2b4c4e3140e9be",
            11663381),
    "macos-arm64":
        BundleMember(
            BUNDLES["omnia-infer-1.7.2-macos-arm64"],
            "bin/gateway-worker-1.7.2-darwin-arm64",
            "8a7ffd6480dc4d8f6a5292fc5847f127f079d6a568cd2fa1e03e16e83c61c2a6",
            11145106),
    "windows-x86_64":
        BundleMember(
            BUNDLES["omnia-infer-1.7.2-windows-x86_64"],
            "bin/gateway-worker-1.7.2-windows-amd64.exe",
            "113121f186d99a1b7738b115318f244bdd3e840802e856ccdc5dd9149df08e51",
            11826176),
})
