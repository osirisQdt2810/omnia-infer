"""The config file's tables, one typed value object each.

    model.py         ModelSpec: a hand-config ``[[models]]`` entry (§2.9)
    served_model.py  ServedModel: one model as the catalog/serving layer sees it (§2.2)
"""

from omnia_infer.config.sections.model import KINDS, CpuBusyOverride, ModelSpec
from omnia_infer.config.sections.served_model import ServedModel

__all__ = ["KINDS", "CpuBusyOverride", "ModelSpec", "ServedModel"]
