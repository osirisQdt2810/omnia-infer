"""The setup API: a managed home's mode and models, chosen over HTTP by an admin token.

    service.py  SetupService: validating a request, and the one job that carries it out
    job.py      SetupJob: the job's state, as a client polls it
"""

from omnia_infer.server.setup.job import JobState, SetupCancelled, SetupJob
from omnia_infer.server.setup.service import SetupRefused, SetupService

__all__ = ["JobState", "SetupCancelled", "SetupJob", "SetupRefused", "SetupService"]
