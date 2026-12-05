"""Each mode a managed install runs in (``cpu``, ``gpu``) on this machine.

    mode_support.py  ModeSupport: supported or why not, on which backend and llama-server
    host_memory.py   HostMemory: the RAM and device memory, and what a mode has to spare
"""

from omnia_infer.managed.modes.host_memory import HostMemory
from omnia_infer.managed.modes.mode_support import ModeSupport

__all__ = ["HostMemory", "ModeSupport"]
