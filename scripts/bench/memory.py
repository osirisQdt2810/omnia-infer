"""What a process tree holds in memory, measured from outside it (1.1; ``PeakFootprint`` 1.2).

    MemorySampler   the peak of a process's descendants, sampled on a thread (resident size, or
                    on macOS the larger of it and the footprint, Metal's buffers counted)
    PeakFootprint   one process's exact lifetime peak footprint on macOS
                    (``ri_lifetime_max_phys_footprint``, kept by the kernel: no sampling gap)

Both read ``proc_pid_rusage`` (a system call: ``top`` would cost the engines a core while it
samples). Used by ``mac_engines`` (D42) and ``stt_models`` (the speech models' fit check).
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
from typing import Optional


class _RusageInfo(ctypes.Structure):
    """``rusage_info_v4``: a 16-byte UUID, then 64-bit counters (36 of them in v4)."""

    _fields_ = [("uuid", ctypes.c_uint8 * 16), *((f"field{i}", ctypes.c_uint64) for i in range(36))]


def _rusage(pid: int, flavor: int) -> Optional[_RusageInfo]:
    """``pid``'s ``rusage_info`` of ``flavor``; None once it is gone (or off macOS)."""
    if sys.platform != "darwin":
        return None
    info = _RusageInfo()
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    if libc.proc_pid_rusage(pid, flavor, ctypes.byref(info)) != 0:
        return None
    return info


class MemorySampler:
    """The peak memory of a process's descendants, sampled on a thread: for each process the
    larger of its resident size (a mapped GGUF's pages count) and, on macOS, its footprint
    (Metal's buffers count), read with ``proc_pid_rusage`` (a system call: ``top`` would cost
    the engines a core while it samples)."""

    #: ``RUSAGE_INFO_V2``'s fields after its 16-byte UUID, all 64-bit: resident size is the 7th
    #: (index 6), physical footprint the 8th.
    _RESIDENT, _FOOTPRINT = 6, 7

    def __init__(self, root_pid: int, interval_s: float = 1.0) -> None:
        self._root = root_pid
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_mib = 0.0

    def __enter__(self) -> MemorySampler:
        self.peak_mib = 0.0
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak_mib = max(self.peak_mib, self.sample())
            self._stop.wait(self._interval)

    def sample(self) -> float:
        pids = self.descendants(self._root)
        if not pids:
            return 0.0
        if sys.platform == "darwin":
            return sum(self._darwin(pid) for pid in pids)
        return self._rss(pids)

    @staticmethod
    def descendants(root: int) -> list[int]:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True)
        children: dict[int, list[int]] = {}
        for line in out.stdout.splitlines():
            pid, ppid = (int(field) for field in line.split())
            children.setdefault(ppid, []).append(pid)
        found, todo = [], list(children.get(root, ()))
        while todo:
            pid = todo.pop()
            found.append(pid)
            todo.extend(children.get(pid, ()))
        return found

    @classmethod
    def _darwin(cls, pid: int) -> float:
        """``pid``'s larger of resident size and footprint, in MiB; 0 once it is gone."""
        info = _rusage(pid, 2)
        if info is None:
            return 0.0
        return max(getattr(info, f"field{cls._RESIDENT}"),
                   getattr(info, f"field{cls._FOOTPRINT}")) / 1024 ** 2

    @staticmethod
    def _rss(pids: list[int]) -> float:
        out = subprocess.run(["ps", "-o", "rss=", "-p", ",".join(map(str, pids))],
                             capture_output=True, text=True).stdout
        return sum(int(kib) for kib in out.split()) / 1024




class PeakFootprint:
    """One process's lifetime peak physical footprint on macOS (``RUSAGE_INFO_V4``'s
    ``ri_lifetime_max_phys_footprint``): what the 0.20 rule (peak x 1.15, rounded up to 100 MiB)
    is computed from. It counts Metal's buffers and never misses a spike between samples."""

    #: ``RUSAGE_INFO_V4``: the flavor, and the counter's index after the UUID.
    FLAVOR, LIFETIME_MAX = 4, 28

    @classmethod
    def mib(cls, pid: int) -> Optional[float]:
        """``pid``'s peak so far in MiB; None once it is gone, or off macOS."""
        info = _rusage(pid, cls.FLAVOR)
        if info is None:
            return None
        return getattr(info, f"field{cls.LIFETIME_MAX}") / 1024 ** 2

    @staticmethod
    def worker_pid(model_id: str, port: int = 0) -> Optional[int]:
        """The speech worker serving ``model_id`` (on ``port``, when given): found by its command
        line, ``-m omnia_infer.engines.worker omnia_infer.engines.stt... --model-id <id>``."""
        out = subprocess.run(["ps", "-A", "-o", "pid=,command="], capture_output=True,
                             text=True).stdout
        for line in out.splitlines():
            pid, _, command = line.strip().partition(" ")
            words = command.split()
            if "omnia_infer.engines.worker" not in words or "--model-id" not in words \
                    or not any(word.startswith("omnia_infer.engines.stt.") for word in words):
                continue
            if words[words.index("--model-id") + 1] != model_id:
                continue
            if port and ("--port" not in words or words[words.index("--port") + 1] != str(port)):
                continue
            return int(pid)
        return None
