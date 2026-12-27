"""One device probe per platform, each ``@register_device_probe``: how to find its devices.

    nvidia.py  NvidiaProbe: NVIDIA GPUs, found with nvidia-smi
    rocm.py    RocmProbe: AMD GPUs, found with rocm-smi
    apple.py   AppleSiliconProbe: Apple Silicon, unified memory
    vulkan.py  VulkanProbe: any GPU with a Vulkan driver; named by a config, never picked by auto
    cpu.py     CpuProbe: any machine, the fallback when no accelerator is found

Importing this package registers every probe; only ``detect()`` and the Container do.
"""

from omnia_infer.core.devices.probes.apple.probe import AppleSiliconProbe
from omnia_infer.core.devices.probes.cpu.probe import CpuProbe
from omnia_infer.core.devices.probes.nvidia.probe import NvidiaProbe
from omnia_infer.core.devices.probes.rocm.probe import RocmProbe
from omnia_infer.core.devices.probes.vulkan.probe import VulkanProbe

__all__ = ["AppleSiliconProbe", "CpuProbe", "NvidiaProbe", "RocmProbe", "VulkanProbe"]
