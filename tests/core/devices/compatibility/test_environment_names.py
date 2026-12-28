"""``Environment.from_report`` keeps each GPU's and the processor's name: what a speed estimate
looks the hardware up by (1.1)."""

from __future__ import annotations

from omnia_infer.core.devices.compatibility.environment import Environment
from omnia_infer.core.devices.machine.report import CpuInfo, GpuInfo, MachineReport


def test_the_report_s_names_reach_the_environment():
    report = MachineReport("linux", "x86_64", "3.12", CpuInfo(8, "x86_64"), 65536,
                           gpus=(GpuInfo("nvidia", 0, "NVIDIA RTX A5000", 24564),
                                 GpuInfo("nvidia", 1, "NVIDIA RTX A5000", 24564)))
    env = Environment.from_report(report)
    assert env.device_names == {"nvidia:0": "NVIDIA RTX A5000", "nvidia:1": "NVIDIA RTX A5000"}
    assert env.cpu_name == "x86_64"
