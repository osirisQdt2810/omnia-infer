"""``HardwareTable``: every row cites its vendor page, names match by their words (the most
words winning), an unknown name has no row, and a processor's speed is its chip's on unified
memory and the conservative prior elsewhere."""

from __future__ import annotations

import pytest

from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.library.catalog.offer.speed.hardware import DeviceSpeed, HardwareTable

TABLE = HardwareTable()


@pytest.mark.parametrize("name, speed", HardwareTable.ROWS.items())
def test_every_row_has_a_vendor_source_and_a_bandwidth(name, speed):
    assert speed.source.startswith("https://"), name
    assert speed.bandwidth_gbps > 0 and speed.fp16_tflops >= 0


@pytest.mark.parametrize("probe_name, bandwidth", [
    ("Apple M4", 120.0),
    ("Apple M4 Pro", 273.0),
    ("Apple M4 Max", 410.0),
    ("Apple M1", 68.0),
    ("NVIDIA GeForce RTX 3060", 360.0),
    ("NVIDIA GeForce RTX 3060 Ti", 448.0),
    ("NVIDIA GeForce RTX 3060 Laptop GPU", 336.0),
    ("NVIDIA RTX A5000", 768.0),
    ("NVIDIA A100-SXM4-80GB", 1935.0),
    ("NVIDIA A100-PCIE-40GB", 1555.0),
    ("NVIDIA H100 80GB HBM3", 3350.0),
    ("NVIDIA H100 PCIe", 2000.0),
    ("AMD Radeon RX 7900 XTX", 960.0),
    ("Intel(R) Xeon(R) CPU", None),
    ("Vulkan GPU", None),
    ("", None),
])
def test_a_probe_name_matches_its_row_by_words(probe_name, bandwidth):
    found = TABLE.speed_of(probe_name)
    assert (found.bandwidth_gbps if found else None) == bandwidth


def test_words_drop_case_punctuation_and_trademarks():
    assert HardwareTable.words("Intel(R) Core(TM) i7") == ["intel", "core", "i7"]
    assert HardwareTable.words("NVIDIA A100-SXM4-80GB") == ["nvidia", "a100", "sxm4", "80gb"]


def test_a_table_of_its_own_rows():
    table = HardwareTable({"fast card": DeviceSpeed(1000.0, 10.0, "https://example.com")})
    assert table.speed_of("The Fast Card 2").bandwidth_gbps == 1000.0
    assert table.speed_of("Apple M4") is None


def test_a_mac_processor_reads_its_chip_and_a_pc_the_prior():
    mac = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384),
                      device_names={"apple:0": "Apple M4 Pro"}, cpu_name="arm")
    pc = Environment(Platform("linux", "x86_64", "cuda"), MemoryModel("discrete", 65536),
                     device_names={"nvidia:0": "NVIDIA GeForce RTX 3060"}, cpu_name="x86_64")
    unknown_mac = Environment(Platform("macos", "arm64", "metal"),
                              MemoryModel("unified", 16384), cpu_name="arm")
    assert TABLE.cpu_speed(mac).bandwidth_gbps == 273.0
    assert TABLE.cpu_speed(pc) is HardwareTable.DISCRETE_CPU
    assert TABLE.cpu_speed(unknown_mac) is HardwareTable.DISCRETE_CPU
