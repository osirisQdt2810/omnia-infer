"""The Apple Silicon probe: the Mac's unified memory, as one device that is always ours."""

from __future__ import annotations

import subprocess
import types

import pytest

import omnia_infer.core.devices.probes.apple.probe as mod
from omnia_infer.core.devices import DeviceError, Reason, Support
from omnia_infer.core.devices.machine.host import Host
from omnia_infer.core.devices.probes.apple.probe import AppleSiliconProbe

_SIXTEEN_GB = 16 * 1024**3


def _sysctl(monkeypatch, memsize=f"{_SIXTEEN_GB}\n", chip="Apple M4\n", level="100\n"):
    answers = {"hw.memsize": memsize, "machdep.cpu.brand_string": chip,
               "kern.memorystatus_level": level}

    def run(args, **_kwargs):
        if answers[args[-1]] is None:
            raise subprocess.CalledProcessError(1, "sysctl")
        return types.SimpleNamespace(stdout=answers[args[-1]])

    monkeypatch.setattr(mod.subprocess, "run", run)


class TestAppleSilicon:
    def test_the_mac_is_one_device_with_its_memory_in_mib(self, monkeypatch):
        _sysctl(monkeypatch)

        [mac] = AppleSiliconProbe().list_devices()

        assert (mac.backend, mac.index, mac.name) == ("apple", 0, "Apple M4")
        assert mac.memory_total_mib == 16384
        assert mac.exclusive and mac.is_free

    def test_a_model_that_fits_the_memory_is_placed(self, monkeypatch):
        """Reported in the wrong unit, a 16 GB Mac would have room for nothing that says how
        much memory it needs, and every request would be a 503."""
        _sysctl(monkeypatch)

        assert AppleSiliconProbe().pick(required_mib=4096) is not None
        assert AppleSiliconProbe().pick(required_mib=32768) is None

    def test_the_memory_in_use_is_what_the_kernel_does_not_count_available(self, monkeypatch):
        """D47: with 40% available, a 16 GB Mac has 60% of its memory in use, so a model
        needing more than the rest is not given the GPU's place as though RAM were empty."""
        _sysctl(monkeypatch, level="40\n")

        [mac] = AppleSiliconProbe().list_devices()

        assert (mac.memory_used_mib, mac.free_mib) == (9830, 6554)
        assert mac.is_free  # still this user's own device
        assert AppleSiliconProbe().pick(required_mib=6000) is not None
        assert AppleSiliconProbe().pick(required_mib=8000) is None

    def test_a_higher_level_means_more_memory_free(self, monkeypatch):
        """``kern.memorystatus_level`` is the percentage AVAILABLE ("System-wide memory free
        percentage" in ``memory_pressure``), not a pressure score: 90 is a quiet Mac."""
        used = {}
        for level in ("90\n", "10\n"):
            _sysctl(monkeypatch, level=level)
            used[level] = AppleSiliconProbe().list_devices()[0].memory_used_mib
        assert used["90\n"] == 1638 and used["10\n"] == 14745

    @pytest.mark.parametrize("level", [None, "nope\n", "140\n"])
    def test_an_unreadable_level_leaves_the_whole_memory(self, monkeypatch, level):
        _sysctl(monkeypatch, level=level)

        assert AppleSiliconProbe().list_devices()[0].memory_used_mib == 0

    def test_an_unnamed_chip_still_has_a_name(self, monkeypatch):
        _sysctl(monkeypatch, chip="\n")

        assert AppleSiliconProbe().list_devices()[0].name == "Apple Silicon"

    def test_an_unreadable_sysctl_is_an_error_not_a_guess(self, monkeypatch):
        def refuse(*_args, **_kwargs):
            raise subprocess.CalledProcessError(1, "sysctl")

        monkeypatch.setattr(mod.subprocess, "run", refuse)

        with pytest.raises(DeviceError):
            AppleSiliconProbe().list_devices()

    @pytest.mark.parametrize(
        "system, machine, expected",
        [
            ("Darwin", "arm64", True),
            ("Darwin", "x86_64", False),
            ("Linux", "arm64", False),
            ("Linux", "x86_64", False),
        ],
    )
    def test_it_is_only_available_on_apple_silicon(self, monkeypatch, system, machine, expected):
        """An Intel Mac has no Metal device MLX can use; left to `auto`, it falls to the CPU."""
        monkeypatch.setattr(mod.platform, "system", lambda: system)
        monkeypatch.setattr(mod.platform, "machine", lambda: machine)

        assert AppleSiliconProbe.available() is expected


class TestWhatAManagedInstallCanRunOnIt:
    def test_apple_silicon_runs_the_metal_build(self):
        assert AppleSiliconProbe.support(Host("macos", "arm64")) == Support.ready("metal")

    def test_an_intel_mac_is_found_but_has_no_gpu_build(self):
        answer = AppleSiliconProbe.support(Host("macos", "x86_64"))
        assert answer.found and answer.reason_code == Reason.UNSUPPORTED_HARDWARE

    def test_another_os_has_none(self):
        assert not AppleSiliconProbe.support(Host("linux", "arm64")).found
