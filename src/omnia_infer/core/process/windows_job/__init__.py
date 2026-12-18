"""Windows's ``ProcessTree``: a model's processes in a job object that kills them when closed.

    job_object.py  WindowsJob, JobApi: the job object and the Win32 calls behind it
"""

from omnia_infer.core.process.windows_job.job_object import JobApi, WindowsJob

__all__ = ["JobApi", "WindowsJob"]
