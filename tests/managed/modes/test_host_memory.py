"""The memory a mode has to spare: half of shared memory, a discrete GPU's less a reserve."""

from __future__ import annotations

from omnia_infer.devices import Device, DeviceProbe, Support
from omnia_infer.managed import HostMemory


def _probe(name, memory, available=True):
    return type(f"Fake{name.title()}", (DeviceProbe,), {
        "registry_name": name, "available": classmethod(lambda cls: available),
        "list_devices": lambda self: [Device(name, 0, name, memory_total_mib=memory)],
    })


def test_shared_memory_gives_half_and_a_gpu_all_but_its_reserve():
    assert HostMemory.shared_budget(16384) == 8192
    assert HostMemory.gpu_budget(24576) == 23552
    assert HostMemory.shared_budget(0) is None and HostMemory.gpu_budget(512) is None


def test_ram_is_the_cpu_probes_and_vram_only_from_hardware_found_here():
    cpu, gpu, absent = _probe("cpu", 32768), _probe("nvidia", 24576), _probe("apple", 65536, False)
    memory = HostMemory([gpu, absent, cpu])
    assert memory.ram_mib() == 32768
    found = Support.ready("cuda")
    assert memory.vram_mib([(gpu, found), (absent, found)]) == 24576
    assert memory.vram_mib([(gpu, Support.absent())]) == 0
