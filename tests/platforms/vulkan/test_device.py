"""The Vulkan probe: the loader, and on Linux a hardware driver; never picked by ``auto``."""

from __future__ import annotations

import pytest

import omnia_llm.platforms.vulkan.device as mod
from omnia_llm.devices import Host, Support, detect
from omnia_llm.platforms.vulkan.device import VulkanProbe

LINUX = Host("linux", "x86_64")


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """``machine(loads=[...], icds=[...])``: the libraries that load, the ICD files present."""
    def setup(loads=(), icds=()):
        monkeypatch.setattr(mod, "_loads", lambda name: name in loads)
        folder = tmp_path / "icd.d"
        folder.mkdir(exist_ok=True)
        for name in icds:
            (folder / name).write_text("{}", encoding="utf-8")
        monkeypatch.setattr(mod, "ICD_DIRS", (folder, tmp_path / "absent"))

    return setup


class TestVulkan:
    def test_windows_needs_the_loader_only(self, machine):
        machine(loads=["vulkan-1.dll"])
        assert VulkanProbe.support(Host("windows", "x86_64")) == Support.ready("vulkan")

    def test_windows_without_it_has_no_gpu(self, machine):
        machine()
        assert not VulkanProbe.support(Host("windows", "x86_64")).found

    def test_linux_needs_a_hardware_driver_too(self, machine):
        machine(loads=["libvulkan.so.1"], icds=["radeon_icd.x86_64.json"])
        assert VulkanProbe.support(LINUX).supported

    def test_the_cpu_pretending_to_be_a_gpu_does_not_count(self, machine):
        """Mesa's lavapipe is installed with the loader on many desktops that have no GPU."""
        machine(loads=["libvulkan.so.1"], icds=["lvp_icd.x86_64.json"])
        assert not VulkanProbe.support(LINUX).found

    def test_a_driver_without_the_loader_is_not_enough(self, machine):
        machine(icds=["nvidia_icd.json"])
        assert not VulkanProbe.support(LINUX).found

    def test_a_mac_has_none(self, machine):
        machine(loads=["libvulkan.so.1", "vulkan-1.dll"])
        assert not VulkanProbe.support(Host("macos", "arm64")).found

    def test_auto_never_picks_it(self, machine, monkeypatch):
        """Ahead of the CPU, it would move every `auto` config on a machine with Vulkan."""
        monkeypatch.setattr(VulkanProbe, "available", classmethod(lambda cls: True))
        assert type(detect("auto")).registry_name != "vulkan"

    def test_it_is_one_device_whose_memory_is_unknown(self):
        [gpu] = VulkanProbe().list_devices()
        assert (gpu.id, gpu.memory_total_mib, gpu.exclusive) == ("vulkan:0", 0, True)
        assert VulkanProbe().pick(required_mib=0) == gpu
