"""The Vulkan probe: the loader, and on Linux a hardware driver; never picked by ``auto``."""

from __future__ import annotations

import pytest

import omnia_infer.core.devices.probes.vulkan.probe as mod
from omnia_infer.core.devices import Reason, Support, detect
from omnia_infer.core.devices.machine.adapters import DisplayAdapters
from omnia_infer.core.devices.machine.host import Host
from omnia_infer.core.devices.probes.vulkan.probe import VulkanProbe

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
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    return setup


class TestVulkan:
    def test_windows_needs_the_loader_only(self, machine):
        machine(loads=["vulkan-1.dll"])
        assert VulkanProbe.support(Host("windows", "x86_64")) == Support.ready("vulkan")

    def test_windows_without_it_has_no_gpu(self, machine, monkeypatch):
        machine()
        monkeypatch.setattr(DisplayAdapters, "_names", ("Microsoft Basic Display Adapter",))
        assert not VulkanProbe.support(Host("windows", "x86_64")).found

    @pytest.mark.parametrize("adapter", ["AMD Radeon RX 7600", "Intel(R) Arc(TM) A770 Graphics"])
    def test_an_amd_or_intel_gpu_without_its_driver_says_so(self, machine, monkeypatch, adapter):
        """Not "no GPU": the fix is a driver, not another computer."""
        machine()
        monkeypatch.setattr(DisplayAdapters, "_names", (adapter,))
        answer = VulkanProbe.support(Host("windows", "x86_64"))
        assert answer.found and answer.reason_code == Reason.DRIVER_MISSING

    def test_linux_needs_a_hardware_driver_too(self, machine):
        machine(loads=["libvulkan.so.1"], icds=["radeon_icd.x86_64.json"])
        assert VulkanProbe.support(LINUX).supported

    @pytest.mark.parametrize("icd", ["lvp_icd.x86_64.json", "swiftshader_icd.json"])
    def test_the_cpu_pretending_to_be_a_gpu_does_not_count(self, machine, icd):
        """Mesa's lavapipe is installed with the loader on many desktops that have no GPU."""
        machine(loads=["libvulkan.so.1"], icds=[icd])
        assert not VulkanProbe.support(LINUX).found

    def test_a_driver_in_the_users_own_data_folder_counts(self, machine, tmp_path):
        machine(loads=["libvulkan.so.1"])
        user = tmp_path / "data" / "vulkan" / "icd.d"
        user.mkdir(parents=True)
        (user / "intel_icd.x86_64.json").write_text("{}", encoding="utf-8")
        assert VulkanProbe.support(LINUX).supported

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
        assert not gpu.memory_known

    def test_a_model_that_declares_its_memory_still_starts_there(self):
        """Unknown is not empty: compared with 0 free, every such model was a permanent 503."""
        assert VulkanProbe().pick(required_mib=0).id == "vulkan:0"
        assert VulkanProbe().pick(required_mib=4096).id == "vulkan:0"
        assert VulkanProbe().pick(required_mib=4096, prefer=["vulkan:0"]).id == "vulkan:0"
