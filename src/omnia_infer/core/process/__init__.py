"""Child processes, engine-agnostic: one argv run, held as one tree, with its own loopback port
and log.

    tree.py           ProcessTree (ABC) + ``for_platform()``: the interface a Worker uses
    posix_group.py    PosixProcessGroup: Linux and macOS, a process group of its own
    windows_job.py    WindowsJob, JobApi: a job object that kills its processes when closed
    loopback_port.py  LoopbackPort: whether a port is free, and waiting for one to answer
    library_path.py   LibraryPath: prepending runtime library folders to a child's environment
    output.py         FailureOutput, RunLog: what a run printed, and why it failed
"""

from omnia_infer.core.process.library_path import LibraryPath
from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.core.process.output import FailureOutput, RunLog
from omnia_infer.core.process.posix_group import PosixProcessGroup
from omnia_infer.core.process.tree import ProcessTree
from omnia_infer.core.process.windows_job import WindowsJob

__all__ = ["FailureOutput", "LibraryPath", "LoopbackPort", "PosixProcessGroup", "ProcessTree",
           "RunLog", "WindowsJob"]
