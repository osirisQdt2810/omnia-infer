"""``SystemChecks``: a Metal device and a tested mlx pass, with the device's family; anything
else says why."""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("mlx.core")

from omnia_ext_mlx.patch.guard import VersionGuard  # noqa: E402
from omnia_ext_mlx.system.checks import CheckReport, SystemChecks  # noqa: E402
from omnia_kernels.core.dispatch import DeviceInfo  # noqa: E402


def _fake_mx(monkeypatch, available=True, name="Apple M4 Pro"):
    metal = types.SimpleNamespace(is_available=lambda: available,
                                  device_info=lambda: {"device_name": name})
    fake = types.SimpleNamespace(metal=metal)
    monkeypatch.setitem(sys.modules, "mlx.core", fake)
    monkeypatch.setattr(sys.modules["mlx"], "core", fake)


def _guard(version: str) -> VersionGuard:
    return VersionGuard("mlx", tested=frozenset({"1.0"}), version=lambda package: version)


def test_a_tested_mlx_on_metal_passes_with_its_architecture(monkeypatch):
    _fake_mx(monkeypatch)

    assert SystemChecks(_guard("1.0")).run() == CheckReport(
        True, device=DeviceInfo("metal", "apple-m4"))


def test_no_metal_device_fails(monkeypatch):
    _fake_mx(monkeypatch, available=False)

    assert SystemChecks().run().reason == "no Metal device"


def test_an_untested_mlx_fails(monkeypatch):
    _fake_mx(monkeypatch)

    report = SystemChecks(_guard("2.0")).run()

    assert not report.ok and "mlx 2.0 is not a version" in report.reason


@pytest.mark.parametrize("info, arch", [
    ({"device_name": "Apple M2 Max"}, "apple-m2"),
    ({"device_name": "Apple Paravirtual device", "architecture": "applegpu_g16g"}, "apple-m4"),
    ({"device_name": "Apple Paravirtual device", "architecture": "unknown"}, "any"),
    ({"device_name": "Paravirtual"}, "any"),
])
def test_the_architecture_comes_from_the_name_else_the_gpu_family(info, arch):
    fake = types.SimpleNamespace(metal=types.SimpleNamespace(device_info=lambda: info))

    assert SystemChecks.arch(fake) == arch
