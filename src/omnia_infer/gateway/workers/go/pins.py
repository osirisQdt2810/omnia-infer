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
    "omnia-infer-1.9.0-linux-x86_64":
        PinnedBundle(
            "1.9.0",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.9.0/"
            "omnia-infer-1.9.0-linux-x86_64.zip"),
    "omnia-infer-1.9.0-macos-arm64":
        PinnedBundle(
            "1.9.0",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.9.0/"
            "omnia-infer-1.9.0-macos-arm64.zip"),
    "omnia-infer-1.9.0-windows-x86_64":
        PinnedBundle(
            "1.9.0",
            "https://github.com/osirisQdt2810/omnia-infer/releases/download/v1.9.0/"
            "omnia-infer-1.9.0-windows-x86_64.zip"),
})

GATEWAY_WORKER: Mapping[str, BundleMember] = MappingProxyType({
    "linux-x86_64":
        BundleMember(
            BUNDLES["omnia-infer-1.9.0-linux-x86_64"],
            "bin/gateway-worker-1.9.0-linux-amd64",
            "5c0a7d64045fc3fb9aa5cdf71ddd6d4b76819e3ddc53c62c18bad32fc77f106f",
            11664205),
    "macos-arm64":
        BundleMember(
            BUNDLES["omnia-infer-1.9.0-macos-arm64"],
            "bin/gateway-worker-1.9.0-darwin-arm64",
            "2e796a1da63d88ec1291aacc91a73da54e2117cc91dbf81f975b12ad59c050cf",
            11145106),
    "windows-x86_64":
        BundleMember(
            BUNDLES["omnia-infer-1.9.0-windows-x86_64"],
            "bin/gateway-worker-1.9.0-windows-amd64.exe",
            "bfaf8f4651a75589f56448dacc4b023d376d3a7bf8d3769c5adab3943fc32cbd",
            11825664),
})
