"""The remove-model step: engine envs, then weights, every mode stopped first.

    step.py  RemoveModelStep, EnvRemoval: the removal, and what it freed
"""

from omnia_infer.coordinator.admin.jobs.steps.remove_model.step import EnvRemoval, RemoveModelStep

__all__ = ["EnvRemoval", "RemoveModelStep"]
