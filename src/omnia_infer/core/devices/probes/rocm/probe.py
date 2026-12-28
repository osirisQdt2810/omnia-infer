"""AMD GPUs, read with ``rocm-smi --json``; a process is pinned with HIP_VISIBLE_DEVICES.

``--showpids`` lists each process as ``"PID<pid>": "<name>, <gpu indices>, ..."``: its owner is
read as on NVIDIA, for ``[devices] exclusive``."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from typing import Optional

from omnia_infer.core.devices import (
    Device,
    DeviceError,
    DeviceProbe,
    Reason,
    Support,
    register_device_probe,
)
from omnia_infer.core.devices.machine.host import Host
from omnia_infer.core.devices.ownership import ProcessOwners

_MIB = 1024 * 1024
_PID = re.compile(r"PID\s*(\d+)")


@register_device_probe("rocm")
class RocmProbe(DeviceProbe):
    accelerator = "rocm"
    priority = 20
    #: Who owns each process; this platform's reader unless a test sets its own.
    owners: Optional[ProcessOwners] = None

    @classmethod
    def available(cls) -> bool:
        return shutil.which("rocm-smi") is not None

    @classmethod
    def support(cls, host: Host) -> Support:
        """Reported, but never run through ROCm: a managed install runs an AMD GPU through the
        Vulkan build until a ROCm build is pinned. So the answer here is only ever why not."""
        if not cls.available():
            return Support.absent()
        if host.system == "windows":
            return Support.refused(
                Reason.UNSUPPORTED_OS, "ROCm is not used on Windows: AMD GPUs run through the "
                "Vulkan driver, which was not found. Install or update AMD's driver.")
        return Support.refused(
            Reason.VULKAN_MISSING, "AMD GPUs run through llama.cpp's Vulkan build, and no Vulkan "
            "driver was found: install the Vulkan loader (libvulkan1) and Mesa's RADV driver.")

    def list_devices(self) -> list[Device]:
        try:
            raw = subprocess.run(
                ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showuse",
                 "--showpids", "--json"],
                check=True, capture_output=True, text=True, timeout=30,
            ).stdout
        except Exception as exc:  # noqa: BLE001
            raise DeviceError(f"could not read rocm-smi: {exc}") from exc
        self.hidden_apps = hidden = {}
        return self.parse(raw, self.owners or ProcessOwners.for_platform(), hidden)

    @staticmethod
    def parse(raw: str, owners: Optional[ProcessOwners] = None,
              hidden: Optional[dict[str, frozenset[int]]] = None) -> list[Device]:
        """rocm-smi's JSON: one ``cardN`` object per GPU, VRAM in bytes, use in percent.

        Keys vary a little across ROCm releases, so each is read defensively; a card whose
        memory cannot be read is reported as busy rather than guessed free. With ``owners``,
        each card's processes are counted as ours or another's (a key with no pid in it is
        another's), and those this machine does not list are put into ``hidden`` by device id.
        """
        data = json.loads(raw or "{}")
        pids: dict[str, list[int]] = {}
        for key, value in data.items():
            if key == "system" and isinstance(value, dict):
                for name, proc in value.items():
                    if isinstance(proc, str) and "," in proc:
                        # "name, gpu(s), vram, sdma, cu" — the second field lists card indices
                        found = _PID.search(str(name))
                        for idx in proc.split(",")[1].split():
                            pids.setdefault(idx.strip(), []).append(
                                int(found.group(1)) if found else -1)
        devices = []
        for key in sorted((k for k in data if k.startswith("card")), key=lambda k: int(k[4:])):
            card = data[key]
            index = int(key[4:])
            total = int(card.get("VRAM Total Memory (B)", 0)) // _MIB
            used = int(card.get("VRAM Total Used Memory (B)", 0)) // _MIB
            util = int(float(str(card.get("GPU use (%)", "0")).strip("%") or 0))
            own, foreign = owners.count(pids.get(str(index), [])) if owners else (0, 0)
            devices.append(Device(
                backend="rocm",
                index=index,
                name=str(card.get("Card series") or card.get("Card SKU") or key),
                memory_total_mib=total,
                memory_used_mib=used if total else 1 << 30,
                utilization_pct=util,
                has_compute_apps=str(index) in pids,
                owners_known=owners is not None,
                own_apps=own,
                foreign_apps=foreign,
                env=(("HIP_VISIBLE_DEVICES", str(index)),),
            ))
            if owners is not None and hidden is not None:
                hidden[devices[-1].id] = owners.hidden(pids.get(str(index), []))
        return devices
