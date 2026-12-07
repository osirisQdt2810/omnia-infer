"""The CPU probe: the fallback that hides every GPU."""

from __future__ import annotations

import types

import omnia_infer.devices.probes.cpu as mod
from omnia_infer.devices import Support, detect
from omnia_infer.devices.machine import Host
from omnia_infer.devices.probes.cpu import CpuProbe


class TestCpu:
    def test_the_cpu_hides_every_gpu(self):
        cpu = detect("cpu").list_devices()[0]
        assert dict(cpu.env) == {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}

    def test_a_managed_install_can_always_run_on_the_cpu(self):
        assert CpuProbe.support(Host("windows", "x86_64")) == Support.ready("cpu")

    def test_windows_memory_is_read_without_sysconf(self, monkeypatch):
        """Windows has no sysconf: read that way, its RAM was 0 and no model fit."""
        monkeypatch.setattr(mod, "os", types.SimpleNamespace(name="nt"))
        monkeypatch.setattr(mod, "_windows_ram_mib", lambda: 16384)
        assert mod._total_ram_mib() == 16384
