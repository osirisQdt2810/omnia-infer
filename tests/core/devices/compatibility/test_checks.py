"""``MacOsAtLeast`` (1.1, D42): a build whose wheels need a newer macOS is refused on an older
one, with the reason; a machine whose macOS is unknown (or that is not a Mac) is not refused.
``Environment.from_report`` carries the report's macOS version."""

from __future__ import annotations

import pytest

from omnia_infer.core.devices.compatibility.checks import MacOsAtLeast
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.devices.machine.report import CpuInfo, MachineReport

MAC = Platform("macos", "arm64", "metal")


def _env(macos):
    return Environment(MAC, MemoryModel("unified", 16384), macos=macos)


@pytest.mark.parametrize("macos, reason", [
    ("14.7.1", "macOS 14.7.1 < 15.0"), ("15.0", None), ("15.6", None), ("26.1", None),
    (None, None)])
def test_an_older_macos_is_refused_and_an_unknown_one_is_not(macos, reason):
    assert MacOsAtLeast("15.0").check(_env(macos)) == reason


def test_the_report_s_macos_reaches_the_environment():
    report = MachineReport("macos", "arm64", "3.13", CpuInfo(10, "arm"), 16384, macos="15.6")
    assert Environment.from_report(report).macos == "15.6"
    linux = MachineReport("linux", "x86_64", "3.13", CpuInfo(8, "x86_64"), 65536)
    assert Environment.from_report(linux).macos is None
