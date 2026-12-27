"""What a device can move and compute, from its vendor's public specification (1.1, D40): the
memory bandwidth a decode is bound by, and the FP16 throughput a prompt is bound by.

Data plus name matching. A name is matched by its words, not its spelling: every word of a
row's name must be among the device's ("NVIDIA GeForce RTX 3060 Ti" holds ``rtx 3060`` and
``rtx 3060 ti``), and the row with the most words wins, so ``apple m4 pro`` beats ``apple m4``.
An unknown device has no row: its speed is not guessed (a Vulkan GPU's name says nothing).

Holds: ``DeviceSpeed``, ``HardwareTable``.
"""

from __future__ import annotations

import dataclasses
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Mapping, Optional

if TYPE_CHECKING:
    from omnia_infer.core.devices.compatibility.environment import Environment

_APPLE_M1_PRO = ("https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-"
                 "powerful-chips-apple-has-ever-built/")
_APPLE_M1_ULTRA = ("https://www.apple.com/newsroom/2022/03/apple-unveils-m1-ultra-the-worlds-"
                   "most-powerful-chip-for-a-personal-computer/")
_APPLE_M2 = ("https://www.apple.com/newsroom/2022/06/apple-unveils-m2-with-breakthrough-"
             "performance-and-capabilities/")
_APPLE_M2_PRO = ("https://www.apple.com/newsroom/2023/01/apple-unveils-m2-pro-and-m2-max-next-"
                 "generation-chips-for-next-level-workflows/")
_APPLE_M2_ULTRA = "https://www.apple.com/newsroom/2023/06/apple-introduces-m2-ultra/"
_APPLE_M3 = ("https://www.apple.com/newsroom/2023/10/apple-unveils-m3-m3-pro-and-m3-max-the-most-"
             "advanced-chips-for-a-personal-computer/")
_APPLE_M3_ULTRA = ("https://www.apple.com/newsroom/2025/03/apple-reveals-m3-ultra-taking-apple-"
                   "silicon-to-a-new-extreme/")
_APPLE_M4_PRO = "https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/"
_APPLE_M5 = ("https://www.apple.com/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-"
             "performance-for-apple-silicon/")
_NV = "https://www.nvidia.com/en-us/"
_AMD = "https://www.amd.com/en/products/"


@dataclasses.dataclass(frozen=True)
class DeviceSpeed:
    """One device's peak figures, as its vendor publishes them."""

    #: Peak memory bandwidth, GB/s (10^9 bytes a second).
    bandwidth_gbps: float
    #: Peak dense FP16 matrix throughput, TFLOPS (FP16 accumulate where the vendor gives two);
    #: 0 when not published, and a prompt's speed is then not estimated.
    fp16_tflops: float = 0.0
    #: The vendor page the figures come from.
    source: str = ""


def _row(bandwidth: float, source: str, tflops: float = 0.0) -> DeviceSpeed:
    return DeviceSpeed(bandwidth, tflops, source)


class HardwareTable:
    """Devices by name, and the processor of a machine whose memory nobody can probe."""

    #: Where a chip has two bins (an M3 Max with 300 or 400 GB/s) and its name does not say
    #: which, the lower: an estimate errs slow, and calibration corrects it.
    ROWS: ClassVar[Mapping[str, DeviceSpeed]] = MappingProxyType({
        # Apple silicon: one unified memory, the CPU's and the GPU's. M1's own page gives no
        # bandwidth; M1 Pro's says 400 GB/s is "nearly 6x that of M1" (LPDDR4X-4266, 128 bit),
        # and M4's is on M4 Pro's page. Apple publishes no FP16 figure for most of its GPUs.
        "apple m1": _row(68.0, _APPLE_M1_PRO),
        "apple m1 pro": _row(200.0, _APPLE_M1_PRO),
        "apple m1 max": _row(400.0, _APPLE_M1_PRO),
        "apple m1 ultra": _row(800.0, _APPLE_M1_ULTRA),
        "apple m2": _row(100.0, _APPLE_M2),
        "apple m2 pro": _row(200.0, _APPLE_M2_PRO),
        "apple m2 max": _row(400.0, _APPLE_M2_PRO),
        "apple m2 ultra": _row(800.0, _APPLE_M2_ULTRA),
        "apple m3": _row(100.0, _APPLE_M3),
        "apple m3 pro": _row(150.0, _APPLE_M3),
        "apple m3 max": _row(300.0, _APPLE_M3),
        "apple m3 ultra": _row(800.0, _APPLE_M3_ULTRA),
        "apple m4": _row(120.0, _APPLE_M4_PRO),
        "apple m4 pro": _row(273.0, _APPLE_M4_PRO),
        "apple m4 max": _row(410.0, _APPLE_M4_PRO),
        "apple m5": _row(153.0, _APPLE_M5),
        # NVIDIA GeForce: FP16 tensor TFLOPS dense, FP16 accumulate.
        "rtx 3060": _row(360.0, _NV + "geforce/graphics-cards/30-series/rtx-3060-3060ti/", 51.0),
        "rtx 3060 laptop": _row(336.0, _NV + "geforce/laptops/30-series/"),
        "rtx 3060 ti": _row(448.0, _NV + "geforce/graphics-cards/30-series/rtx-3060-3060ti/"),
        "rtx 3070": _row(448.0, _NV + "geforce/graphics-cards/30-series/rtx-3070-3070ti/"),
        "rtx 3070 ti": _row(608.0, _NV + "geforce/graphics-cards/30-series/rtx-3070-3070ti/"),
        "rtx 3080": _row(760.0, _NV + "geforce/graphics-cards/30-series/rtx-3080-3080ti/"),
        "rtx 3080 ti": _row(912.0, _NV + "geforce/graphics-cards/30-series/rtx-3080-3080ti/"),
        "rtx 3090": _row(936.0, _NV + "geforce/graphics-cards/30-series/rtx-3090-3090ti/",
                         142.0),
        "rtx 3090 ti": _row(1008.0, _NV + "geforce/graphics-cards/30-series/rtx-3090-3090ti/"),
        "rtx 4060": _row(272.0, _NV + "geforce/graphics-cards/40-series/rtx-4060-4060ti/"),
        "rtx 4060 ti": _row(288.0, _NV + "geforce/graphics-cards/40-series/rtx-4060-4060ti/"),
        "rtx 4070": _row(504.0, _NV + "geforce/graphics-cards/40-series/rtx-4070-family/"),
        "rtx 4080": _row(717.0, _NV + "geforce/graphics-cards/40-series/rtx-4080-family/"),
        "rtx 4090": _row(1008.0, _NV + "geforce/graphics-cards/40-series/rtx-4090/", 330.0),
        "rtx 5090": _row(1792.0, _NV + "geforce/graphics-cards/50-series/rtx-5090/"),
        # NVIDIA professional and data centre.
        "rtx a5000": _row(768.0, _NV + "design-visualization/rtx-a5000/", 111.0),
        "rtx a6000": _row(768.0, _NV + "design-visualization/rtx-a6000/", 155.0),
        "a100": _row(1555.0, _NV + "data-center/a100/", 312.0),
        "a100 80gb": _row(1935.0, _NV + "data-center/a100/", 312.0),
        "h100": _row(3350.0, _NV + "data-center/h100/", 989.0),
        "h100 pcie": _row(2000.0, _NV + "data-center/h100/", 756.0),
        "l4": _row(300.0, _NV + "data-center/l4/", 121.0),
        "t4": _row(320.0, _NV + "data-center/tesla-t4/", 65.0),
        # AMD, for ROCm.
        "rx 7900 xtx": _row(960.0, _AMD + "graphics/desktops/radeon/7000-series/"
                            "amd-radeon-rx-7900xtx.html"),
        "mi300x": _row(5300.0, _AMD + "accelerators/instinct/mi300/mi300x.html"),
    })
    #: A processor with its own memory (x86, a discrete GPU beside it): no probe reads the
    #: memory's speed, so a conservative prior below dual-channel DDR4-3200's 51.2 GB/s peak
    #: (JEDEC JESD79-4); calibration replaces it with what this machine does.
    DISCRETE_CPU: ClassVar[DeviceSpeed] = DeviceSpeed(
        40.0, 0.0, "https://www.jedec.org/standards-documents/docs/jesd79-4a")

    def __init__(self, rows: Optional[Mapping[str, DeviceSpeed]] = None) -> None:
        source = self.ROWS if rows is None else rows
        #: Each row's words, most words first: the first row whose words a name holds wins.
        self._rows = sorted(((frozenset(self.words(name)), speed)
                             for name, speed in source.items()), key=lambda row: -len(row[0]))

    @staticmethod
    def words(name: str) -> list[str]:
        """``name`` as lower-case words, punctuation and trademark marks dropped:
        ``"NVIDIA A100-SXM4-80GB"`` -> ``["nvidia", "a100", "sxm4", "80gb"]``."""
        return re.findall(r"[a-z0-9]+", re.sub(r"\((tm|r)\)", " ", name.lower()))

    def speed_of(self, name: str) -> Optional[DeviceSpeed]:
        """The row a device's ``name`` (as its probe reports it) matches; None for none."""
        held = set(self.words(name))
        for words, speed in self._rows:
            if words and words <= held:
                return speed
        return None

    def cpu_speed(self, env: "Environment") -> DeviceSpeed:
        """The processor's: on unified memory, its chip's (a Mac's chip name is its GPU's),
        else :attr:`DISCRETE_CPU`."""
        if env.memory.kind == "unified":
            for name in (*env.device_names.values(), env.cpu_name):
                found = self.speed_of(name)
                if found is not None:
                    return found
        return self.DISCRETE_CPU
