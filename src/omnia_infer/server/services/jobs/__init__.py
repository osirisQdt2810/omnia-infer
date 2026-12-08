"""Long work with progress and cancel: one ``Job`` per prepare/fetch/selection/remove (§2.6).

    board.py            JobBoard, JobRunner, Job, CancelToken, MonotonicProgress, JobStep, STATES
    ensure_engine.py    EnsureEngineStep: an engine's requirements for a mode (prepare only)
    fetch_weights.py    FetchWeightsStep: a model's pinned assets (selection only)
    remove_model.py     RemoveModelStep, EnvRemoval: engine envs (EngineService.remove_env),
                        then weights
    apply_selection.py  ApplySelectionStep: write config, ConfigSwap
    warm.py             WarmStep: load
"""

from omnia_infer.server.services.jobs.apply_selection import ApplySelectionStep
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
from omnia_infer.server.services.jobs.warm import WarmStep

__all__ = ["STATES", "ApplySelectionStep", "CancelToken", "EnsureEngineStep", "FetchWeightsStep",
           "Job", "JobBoard", "JobRunner", "JobStep", "MonotonicProgress", "RemoveModelStep",
           "WarmStep"]
