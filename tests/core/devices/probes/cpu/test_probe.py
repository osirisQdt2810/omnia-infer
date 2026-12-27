"""The CPU probe: the fallback that hides every GPU."""

from __future__ import annotations

import types

import omnia_infer.core.devices.probes.cpu.probe as mod
from omnia_infer.core.devices import Support, detect
from omnia_infer.core.devices.machine.host import Host
from omnia_infer.core.devices.probes.cpu.probe import CpuProbe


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

    def test_linux_ram_in_use_is_read_from_mem_available(self, monkeypatch, tmp_path):
        meminfo = tmp_path / "meminfo"
        meminfo.write_text("MemTotal:       65536000 kB\nMemAvailable:   40960000 kB\n")
        monkeypatch.setattr(mod, "os", types.SimpleNamespace(name="posix"))
        monkeypatch.setattr(mod, "_MEMINFO", str(meminfo))
        monkeypatch.setattr(mod, "_total_ram_mib", lambda: 64000)
        assert mod._available_ram_mib() == 40000
        assert CpuProbe().list_devices()[0].free_mib == 40000

    def test_unreadable_available_ram_reports_none_in_use(self, monkeypatch, tmp_path):
        monkeypatch.setattr(mod, "os", types.SimpleNamespace(name="posix"))
        monkeypatch.setattr(mod, "_MEMINFO", str(tmp_path / "missing"))
        monkeypatch.setattr(mod, "_total_ram_mib", lambda: 64000)
        assert mod._available_ram_mib() is None
        assert CpuProbe().list_devices()[0].memory_used_mib == 0
