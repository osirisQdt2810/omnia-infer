"""Long work with progress and cancel: one ``Job`` per prepare/fetch/remove (§2.6).

    board.py            JobBoard, JobRunner, Job, CancelToken, MonotonicProgress, JobStep, STATES
    ensure_engine/      EnsureEngineStep: an engine's requirements for a mode (prepare only)
    fetch_weights/      FetchWeightsStep: a model's pinned assets (fetch only)
    remove_model/       RemoveModelStep, EnvRemoval: engine envs (EngineService.remove_env),
                        then weights, every mode stopped first; what it freed
    calibrate/          CalibrateStep, StreamTiming: this machine's decode speed on an engine,
                        measured after a prepare or a fetch (1.1, D40); never fails its job

Each step (a ``JobStep``) is a subpackage of its own, its module ``step.py``.
"""

from omnia_infer.coordinator.admin.jobs.board import (
    STATES,
    CancelToken,
    Job,
    JobBoard,
    JobRunner,
    JobStep,
    MonotonicProgress,
)
from omnia_infer.coordinator.admin.jobs.steps.calibrate import CalibrateStep, StreamTiming
from omnia_infer.coordinator.admin.jobs.steps.ensure_engine import EnsureEngineStep
from omnia_infer.coordinator.admin.jobs.steps.fetch_weights import FetchWeightsStep
from omnia_infer.coordinator.admin.jobs.steps.remove_model import RemoveModelStep

__all__ = ["STATES", "CalibrateStep", "CancelToken", "EnsureEngineStep", "FetchWeightsStep", "Job",
           "JobBoard", "JobRunner", "JobStep", "MonotonicProgress", "RemoveModelStep",
           "StreamTiming"]
