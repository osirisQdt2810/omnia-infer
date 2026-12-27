"""Requirement sizes: a pinned archive or wheel carries its exact size in bytes (the fetch
verifies it) and shows it in whole MiB, rounded up — never a byte count read as MiB."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.builds.requirements import (
    BinaryRequirement,
    BundleMember,
    ExtensionRequirement,
    GpuLibsRequirement,
    InstallPlan,
    PinnedBundle,
)
from omnia_infer.engines.registry import ENGINES

#: Far above any engine's real download, far below a byte count read as MiB (17 TB).
_PLAUSIBLE_MIB = 20_000

_PLATFORMS = [Platform(os_name, arch, accelerator) for os_name, arch, accelerator in (
    ("macos", "arm64", "metal"), ("macos", "arm64", "cpu"), ("linux", "x86_64", "cpu"),
    ("linux", "x86_64", "cuda"), ("linux", "x86_64", "rocm"), ("linux", "x86_64", "vulkan"),
    ("windows", "x86_64", "cpu"), ("windows", "x86_64", "cuda"),
    ("windows", "x86_64", "vulkan"))]


def test_a_binary_shows_its_bytes_in_whole_mib_rounded_up():
    step = BinaryRequirement("https://x/a.tar.gz", "0" * 64, 17_066_377, "bin/x")
    assert step.size_mib == 18
    assert InstallPlan((step,)).total_mib == 18


def test_gpu_libraries_show_their_bytes_in_whole_mib():
    step = GpuLibsRequirement("12.8", "https://x/w.whl", "0" * 64, 594_346_921)
    assert step.size_mib == 595


def test_an_extension_wheel_shows_its_bytes_and_is_a_runtime_add_on():
    kit = PinnedBundle("1.1.0", "https://x/v1.1.0/omnia-infer-1.1.0-macos-arm64.zip?x=1")
    step = ExtensionRequirement("omnia-kernels", BundleMember(
        kit, "wheels/omnia_kernels-1.1.0-py3-none-any.whl", "0" * 64, 1_000_001))

    assert step.size_mib == 2
    assert step.filename == "omnia_kernels-1.1.0-py3-none-any.whl"
    assert step.describe() == "runtime add-ons"
    assert (kit.name, step.member.version) == ("omnia-infer-1.1.0-macos-arm64.zip", "1.1.0")


def test_the_mac_llamacpp_runtime_is_its_pinned_archive_size():
    """The smoke test's "17066.4 GB": the macOS arm64 llama.cpp archive is 17,066,377 bytes."""
    env = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
    plan = ENGINES.get("llamacpp")().requirements(Mode.CPU, env)
    (archive,) = plan.steps
    assert archive.archive_bytes == 17_066_377
    assert plan.total_mib == 18


@pytest.mark.parametrize("platform", _PLATFORMS, ids=lambda p: f"{p.os}-{p.arch}-{p.accelerator}")
def test_every_engine_plan_is_a_plausible_size(platform):
    env = Environment(platform, MemoryModel("discrete", 24576))
    for name in ENGINES.names():
        for mode in Mode:
            plan = ENGINES.get(name)().requirements(mode, env)
            assert plan.total_mib < _PLAUSIBLE_MIB, (name, mode, plan.total_mib)
