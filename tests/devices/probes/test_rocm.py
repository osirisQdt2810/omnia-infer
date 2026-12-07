"""The ROCm probe: rocm-smi's JSON, and pinning a card."""

from __future__ import annotations

import json

import pytest

from omnia_infer.devices import Reason
from omnia_infer.devices.machine import Host
from omnia_infer.devices.probes.rocm import RocmProbe


class TestRocm:
    RAW = json.dumps({
        "card0": {"Card series": "Instinct MI210", "VRAM Total Memory (B)": str(64 * 1024**3),
                  "VRAM Total Used Memory (B)": str(10 * 1024**2), "GPU use (%)": "0"},
        "card1": {"Card series": "Instinct MI210", "VRAM Total Memory (B)": str(64 * 1024**3),
                  "VRAM Total Used Memory (B)": str(30 * 1024**3), "GPU use (%)": "95"},
        "system": {"PID 123": "python, 1, 30000000000, 0, 0"},
    })

    def test_it_reads_memory_use_and_pids(self):
        cards = RocmProbe.parse(self.RAW)
        assert [(c.index, c.memory_total_mib, c.is_free) for c in cards] == [
            (0, 65536, True), (1, 65536, False)]
        assert cards[1].has_compute_apps

    def test_a_card_is_pinned_with_hip_visible_devices(self):
        assert dict(RocmProbe.parse(self.RAW)[0].env) == {"HIP_VISIBLE_DEVICES": "0"}

    def test_a_card_whose_memory_cannot_be_read_is_busy_not_free(self):
        cards = RocmProbe.parse(json.dumps({"card0": {"Card series": "x"}}))
        assert not cards[0].is_free


class TestWhatAManagedInstallCanRunOnIt:
    """Found and reported, never run through ROCm: the Vulkan build runs AMD GPUs."""

    @pytest.fixture(autouse=True)
    def rocm_smi(self, monkeypatch):
        monkeypatch.setattr(RocmProbe, "available", classmethod(lambda cls: True))

    def test_on_windows_rocm_is_an_unsupported_os(self):
        answer = RocmProbe.support(Host("windows", "x86_64"))
        assert answer.found and answer.reason_code == Reason.UNSUPPORTED_OS

    def test_on_linux_it_needs_the_vulkan_driver(self):
        answer = RocmProbe.support(Host("linux", "x86_64"))
        assert answer.found and answer.reason_code == Reason.VULKAN_MISSING

    def test_without_rocm_smi_there_is_nothing(self, monkeypatch):
        monkeypatch.setattr(RocmProbe, "available", classmethod(lambda cls: False))
        assert not RocmProbe.support(Host("linux", "x86_64")).found
