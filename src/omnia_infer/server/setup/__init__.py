"""The setup API: a managed home's mode and models, chosen over HTTP by an admin token.

    service.py  SetupService: the API itself, and the one job at a time
    request.py  SetupRequest: a ``PUT /setup`` body, read against what is served now
    planner.py  SetupPlanner: whether the selection runs here, and what must be fetched for it
    runner.py   SetupRunner: fetch, swap the gateway onto the new config, load; JobFailure codes
    job.py      SetupJob: the job's state, as a client polls it
    errors.py   SetupRefused, LoadFailed
"""

from omnia_infer.server.setup.errors import LoadFailed, SetupRefused
from omnia_infer.server.setup.job import JobState, SetupCancelled, SetupJob
from omnia_infer.server.setup.planner import Fetch, SetupPlanner
from omnia_infer.server.setup.request import SetupRequest
from omnia_infer.server.setup.runner import JobFailure, SetupRunner
from omnia_infer.server.setup.service import SetupService

__all__ = ["Fetch", "JobFailure", "JobState", "LoadFailed", "SetupCancelled", "SetupJob",
           "SetupPlanner", "SetupRefused", "SetupRequest", "SetupRunner", "SetupService"]
