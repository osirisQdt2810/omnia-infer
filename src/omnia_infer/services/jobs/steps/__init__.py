"""One ``JobStep`` subclass per kind of long work (§2.6, §2.8).

    job_step.py             JobStep (ABC): run(progress, cancel)
    ensure_engine_step.py   EnsureEngineStep: an engine's requirements for a mode (prepare only)
    fetch_weights_step.py   FetchWeightsStep: a model's pinned assets (selection only)
    remove_model_step.py    RemoveModelStep: weights, then EngineService.prune()
    apply_selection_step.py ApplySelectionStep: write config, ConfigSwap
    warm_step.py            WarmStep: load
"""

from omnia_infer.services.jobs.steps.apply_selection_step import ApplySelectionStep
from omnia_infer.services.jobs.steps.ensure_engine_step import EnsureEngineStep
from omnia_infer.services.jobs.steps.fetch_weights_step import FetchWeightsStep
from omnia_infer.services.jobs.steps.job_step import JobStep
from omnia_infer.services.jobs.steps.remove_model_step import RemoveModelStep
from omnia_infer.services.jobs.steps.warm_step import WarmStep

__all__ = ["ApplySelectionStep", "EnsureEngineStep", "FetchWeightsStep", "JobStep",
           "RemoveModelStep", "WarmStep"]
