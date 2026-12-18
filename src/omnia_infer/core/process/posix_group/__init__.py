"""Linux and macOS's ``ProcessTree``: a model's processes as one process group.

    session.py  PosixProcessGroup: a process group in a session of its own
"""

from omnia_infer.core.process.posix_group.session import PosixProcessGroup

__all__ = ["PosixProcessGroup"]
