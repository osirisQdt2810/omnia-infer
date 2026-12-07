"""The NVIDIA probe: nvidia-smi's output, and pinning a card."""

from __future__ import annotations

import types

import pytest

from omnia_infer.devices import DeviceError, Reason, Support
from omnia_infer.devices.machine import DisplayAdapters, Host
from omnia_infer.devices.probes.nvidia import NvidiaProbe


class TestNvidia:
    ROWS = ("0, NVIDIA RTX A5000, 24564, 52, 0, GPU-aaa\n"
            "7, NVIDIA RTX A5000, 24564, 13825, 0, GPU-hhh\n")
    APPS = "GPU-hhh, 4016306\n"

    def test_it_reads_the_real_format(self):
        cards = NvidiaProbe.parse(self.ROWS, self.APPS)
        assert [(c.index, c.memory_used_mib, c.has_compute_apps) for c in cards] == [
            (0, 52, False), (7, 13825, True)]

    def test_a_card_is_pinned_by_the_index_nvidia_smi_reported(self):
        """CUDA numbers cards fastest first unless told otherwise, nvidia-smi by PCI bus: without
        the order, "7" can be another card than the one found free."""
        assert dict(NvidiaProbe.parse(self.ROWS, "")[1].env) == {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "7"}

    def test_an_unreadable_tool_is_an_error_not_a_guess(self, monkeypatch):
        import omnia_infer.devices.probes.nvidia as mod

        def boom(_args):
            raise FileNotFoundError("nvidia-smi")

        monkeypatch.setattr(mod, "_run", boom)
        with pytest.raises(DeviceError):
            NvidiaProbe().list_devices()


WINDOWS = Host("windows", "x86_64", cuda_needed=(12, 4))
BANNER = """+-----------------------------------------------------------------------------+
| NVIDIA-SMI 551.86       Driver Version: 551.86       CUDA Version: {cuda}     |
+-----------------------------------------------------------------------------+
"""


class TestWhatAManagedInstallCanRunOnIt:
    """What the probe answers for a managed llama.cpp build: no GPU, no driver, or a driver too
    old for the pinned CUDA build, read from nvidia-smi or, without it, from nvcuda.dll."""

    @pytest.fixture
    def windows(self, monkeypatch):
        """A Windows machine with ``smi`` (nvidia-smi's banner CUDA, or None for no nvidia-smi),
        ``nvcuda`` (the DLL's version, or None) and ``adapters`` (display adapter names)."""
        import omnia_infer.devices.probes.nvidia as mod

        def setup(smi=None, nvcuda=None, adapters=()):
            monkeypatch.setattr(mod.shutil, "which", lambda name: "nvidia-smi" if smi else None)
            monkeypatch.setattr(mod, "_run", lambda args: BANNER.format(cuda=smi))
            monkeypatch.setattr(mod, "os", types.SimpleNamespace(name="nt"))
            monkeypatch.setattr(mod, "_nvcuda_version", lambda: nvcuda)
            monkeypatch.setattr(DisplayAdapters, "_names", tuple(adapters))

        return setup

    def test_a_current_driver_runs_the_cuda_build(self, windows):
        windows(smi="12.8")
        assert NvidiaProbe.support(WINDOWS) == Support.ready("cuda")

    def test_an_old_driver_is_refused_naming_both_versions(self, windows):
        windows(smi="11.8")
        answer = NvidiaProbe.support(WINDOWS)
        assert (answer.found, answer.supported, answer.reason_code) == (
            True, False, Reason.DRIVER_TOO_OLD)
        assert "CUDA 11.8; 12.4 or newer is needed" in answer.reason

    def test_without_nvidia_smi_the_driver_dll_is_asked(self, windows):
        windows(nvcuda=(12, 6))
        assert NvidiaProbe.support(WINDOWS).supported

    def test_an_nvidia_card_without_its_driver_says_so(self, windows):
        windows(adapters=["NVIDIA GeForce RTX 4060", "Intel(R) UHD Graphics"])
        answer = NvidiaProbe.support(WINDOWS)
        assert answer.found and answer.reason_code == Reason.DRIVER_MISSING

    def test_no_nvidia_card_is_no_gpu_and_not_found(self, windows):
        windows(adapters=["AMD Radeon RX 7600"])
        answer = NvidiaProbe.support(WINDOWS)
        assert not answer.found and answer.reason_code == Reason.NO_GPU

    def test_with_no_cuda_build_pinned_it_is_refused(self, windows):
        windows(smi="12.8")
        answer = NvidiaProbe.support(Host("windows", "arm64"))
        assert answer.reason_code == Reason.NO_BUILD

    def test_on_linux_a_current_driver_runs_the_cuda_build(self, windows):
        windows(smi="12.6")
        linux = Host("linux", "x86_64", cuda_needed=(12, 4))
        assert NvidiaProbe.support(linux) == Support.ready("cuda")

    def test_on_linux_an_old_driver_is_refused_so_vulkan_can_answer(self, windows):
        windows(smi="11.4")
        answer = NvidiaProbe.support(Host("linux", "x86_64", cuda_needed=(12, 4)))
        assert answer.reason_code == Reason.DRIVER_TOO_OLD

    def test_a_mac_has_none(self):
        assert not NvidiaProbe.support(Host("macos", "arm64")).found
