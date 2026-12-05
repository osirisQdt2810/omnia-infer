"""A launched model's processes, held as one tree per operating system.

    tree.py     ProcessTree, the interface ProcessEngine uses, and ``for_platform()``
    posix.py    Linux and macOS: a process group of its own
    windows.py  Windows: a job object that kills its processes when it is closed
"""

from omnia_infer.engines.processes.posix import PosixProcessGroup
from omnia_infer.engines.processes.tree import ProcessTree
from omnia_infer.engines.processes.windows import WindowsJob

__all__ = ["PosixProcessGroup", "ProcessTree", "WindowsJob"]
