"""``Platform.family``: what a cluster's machines must share, ``<os>/<accelerator>``."""

from __future__ import annotations

from omnia_infer.core.devices.compatibility.environment import Platform


def test_the_family_is_the_os_and_the_accelerator():
    assert Platform("linux", "x86_64", "cuda").family == "linux/cuda"
    assert Platform("macos", "arm64", "metal").family == "macos/metal"
