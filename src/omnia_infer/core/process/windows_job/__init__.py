"""Windows's ``ProcessTree``: a model's processes in a job object that kills them when closed.

    tree.py  Puts them in a Windows job, which ends with the server.
"""

from omnia_infer.core.process.windows_job.tree import JobApi, WindowsJob

__all__ = ["JobApi", "WindowsJob"]
