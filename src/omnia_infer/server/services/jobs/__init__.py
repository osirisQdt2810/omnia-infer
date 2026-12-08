"""Long work with progress and cancel: one ``Job`` per prepare/fetch/remove (§2.6).

    board.py            JobBoard, JobRunner, Job, CancelToken, MonotonicProgress, JobStep, STATES
    ensure_engine.py    EnsureEngineStep: an engine's requirements for a mode (prepare only)
    fetch_weights.py    FetchWeightsStep: a model's pinned assets (fetch only)
    remove_model.py     RemoveModelStep, EnvRemoval: engine envs (EngineService.remove_env),
                        then weights, every mode stopped first; what it freed
"""

from omnia_infer.server.services.jobs.board import (
    STATES,
    CancelToken,
    Job,
    JobBoard,
    JobRunner,
    JobStep,
    MonotonicProgress,
)
from omnia_infer.server.services.jobs.ensure_engine import EnsureEngineStep
from omnia_infer.server.services.jobs.fetch_weights import FetchWeightsStep
from omnia_infer.server.services.jobs.remove_model import RemoveModelStep

__all__ = ["STATES", "CancelToken", "EnsureEngineStep", "FetchWeightsStep", "Job", "JobBoard",
           "JobRunner", "JobStep", "MonotonicProgress", "RemoveModelStep"]
