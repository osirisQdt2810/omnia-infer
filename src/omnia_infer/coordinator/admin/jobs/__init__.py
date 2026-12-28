"""Long work with progress and cancel: one ``Job`` per prepare/fetch/remove (§2.6).

    board.py   JobBoard, JobRunner, Job, STATES
    base.py    What every step of a task must offer: run, say how far, stop when asked.
    routes.py  The addresses that follow or cancel a long task.
    steps/     The steps a task can be made of, one folder each.

Each step (a ``JobStep``) is a subpackage of its own, its module ``step.py``.
"""

from omnia_infer.coordinator.admin.jobs.base import CancelToken, JobStep, MonotonicProgress
from omnia_infer.coordinator.admin.jobs.board import STATES, Job, JobBoard, JobRunner
from omnia_infer.coordinator.admin.jobs.steps.calibrate import CalibrateStep, StreamTiming
from omnia_infer.coordinator.admin.jobs.steps.ensure_engine import EnsureEngineStep
from omnia_infer.coordinator.admin.jobs.steps.fetch_weights import FetchWeightsStep
from omnia_infer.coordinator.admin.jobs.steps.remove_model import RemoveModelStep

__all__ = ["STATES", "CalibrateStep", "CancelToken", "EnsureEngineStep", "FetchWeightsStep", "Job",
           "JobBoard", "JobRunner", "JobStep", "MonotonicProgress", "RemoveModelStep",
           "StreamTiming"]
