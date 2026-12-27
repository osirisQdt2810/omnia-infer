"""NVIDIA GPUs, read with ``nvidia-smi``; a process is pinned with CUDA_VISIBLE_DEVICES.

Each card's compute processes (``--query-compute-apps``) are counted as this server's own
user's or another's (:class:`~omnia_infer.core.devices.ownership.ProcessOwners`), for
``[devices] exclusive``. A process ``nvidia-smi`` does not list (another container's, often) is
not seen at all."""

from __future__ import annotations

import os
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
from omnia_infer.core.devices.machine.adapters import DisplayAdapters
from omnia_infer.core.devices.machine.host import Host
from omnia_infer.core.devices.ownership import ProcessOwners

#: nvidia-smi's banner names the newest CUDA the installed driver runs.
_CUDA_VERSION = re.compile(r"CUDA Version:\s*(\d+)\.(\d+)")


def _run(args: list[str]) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=30).stdout


def _driver_cuda() -> Optional[tuple[int, int]]:
    """The newest CUDA the installed driver runs: nvidia-smi's banner, else ``nvcuda.dll``'s
    ``cuDriverGetVersion`` on Windows. None when there is no driver to ask."""
    if shutil.which("nvidia-smi"):
        try:
            found = _CUDA_VERSION.search(_run(["nvidia-smi"]))
        except Exception:  # noqa: BLE001 - asked again below, or no driver
            found = None
        if found:
            return int(found.group(1)), int(found.group(2))
    if os.name == "nt":
        return _nvcuda_version()
    return None


def _nvcuda_version() -> Optional[tuple[int, int]]:
    import ctypes

    try:
        library = ctypes.WinDLL("nvcuda.dll")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return None
    version = ctypes.c_int()
    if library.cuDriverGetVersion(ctypes.byref(version)) != 0:
        return None
    return version.value // 1000, version.value % 1000 // 10


def _dotted(version: tuple[int, int]) -> str:
    return f"{version[0]}.{version[1]}"


@register_device_probe("nvidia")
class NvidiaProbe(DeviceProbe):
    accelerator = "cuda"
    priority = 10
    #: Who owns each compute process; this platform's reader unless a test sets its own.
    owners: Optional[ProcessOwners] = None

    @classmethod
    def available(cls) -> bool:
        return shutil.which("nvidia-smi") is not None

    @classmethod
    def support(cls, host: Host) -> Support:
        """CUDA on Windows and Linux, when the driver runs the pinned build's CUDA. A GPU found
        without a driver that does is GPU mode's answer: not supported, and why (the card is not
        run through the Vulkan build instead)."""
        if host.system in ("windows", "linux"):
            return cls._cuda_support(host)
        return Support.absent()

    @classmethod
    def _cuda_support(cls, host: Host) -> Support:
        driver = _driver_cuda()
        if driver is None:
            if DisplayAdapters.any("nvidia"):
                return Support.refused(Reason.DRIVER_MISSING, "An NVIDIA GPU was found but not "
                                       "its driver: install NVIDIA's driver to use it.")
            return Support.absent()
        if host.cuda_needed is None:
            return Support.refused(Reason.NO_BUILD, "No CUDA build of llama.cpp is pinned for "
                                   f"{host.system.title()} on {host.arch}.")
        if driver < host.cuda_needed:
            return Support.refused(
                Reason.DRIVER_TOO_OLD, f"NVIDIA driver supports CUDA {_dotted(driver)}; "
                f"{_dotted(host.cuda_needed)} or newer is needed: update the driver.")
        return Support.ready("cuda")

    def list_devices(self) -> list[Device]:
        try:
            rows = _run([
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,uuid",
                "--format=csv,noheader,nounits",
            ])
            apps = _run([
                "nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                "--format=csv,noheader,nounits",
            ])
        except Exception as exc:  # noqa: BLE001 - one clear failure for the caller
            raise DeviceError(f"could not read nvidia-smi: {exc}") from exc
        self.hidden_apps = hidden = {}
        return self.parse(rows, apps, self.owners or ProcessOwners.for_platform(), hidden)

    @staticmethod
    def parse(rows: str, apps: str, owners: Optional[ProcessOwners] = None,
              hidden: Optional[dict[str, frozenset[int]]] = None) -> list[Device]:
        """``--query-gpu`` rows and ``--query-compute-apps`` rows (``pid, gpu_uuid, ...``) as
        devices; with ``owners``, each card's processes are counted as ours or another's (a pid
        that is not a number is another's), and those this machine does not list are put into
        ``hidden`` by device id."""
        pids: dict[str, list[int]] = {}
        for line in apps.splitlines():
            fields = [p.strip() for p in line.split(",")]
            if len(fields) >= 2 and fields[1]:
                pids.setdefault(fields[1], []).append(int(fields[0]) if fields[0].isdigit()
                                                      else -1)
        devices = []
        for line in rows.splitlines():
            if not line.strip():
                continue
            index, name, total, used, util, uuid = (p.strip() for p in line.split(","))
            own, foreign = owners.count(pids.get(uuid, [])) if owners else (0, 0)
            devices.append(Device(
                backend="nvidia",
                index=int(index),
                name=name,
                memory_total_mib=int(total),
                memory_used_mib=int(used),
                utilization_pct=int(util),
                has_compute_apps=uuid in pids,
                owners_known=owners is not None,
                own_apps=own,
                foreign_apps=foreign,
                # The WHOLE process, including anything a library does at import time, then
                # cannot see the other cards — a flag would leave room for a stray allocation.
                # In nvidia-smi's order: CUDA's own is fastest first, and in it "7" can be
                # another card than the one found free.
                env=(("CUDA_DEVICE_ORDER", "PCI_BUS_ID"), ("CUDA_VISIBLE_DEVICES", index)),
            ))
            if owners is not None and hidden is not None:
                hidden[devices[-1].id] = owners.hidden(pids.get(uuid, []))
        return devices
