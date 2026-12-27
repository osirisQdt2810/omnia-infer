"""Linux and macOS's ``ProcessTree``: a model's processes as one process group.

    tree.py  Puts a program and its children in one group, so that all of them end.
"""

from omnia_infer.core.process.posix_group.tree import PosixProcessGroup

__all__ = ["PosixProcessGroup"]
