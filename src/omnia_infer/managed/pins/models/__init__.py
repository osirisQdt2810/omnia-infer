"""The models a managed install may fetch, and which to recommend in each mode.

    model_pin.py      ModelPin: one model's files, and what it takes per mode (ModeFit)
    catalog.py        ModelCatalog: the per-mode rule (fit, viability, the default)
    text_models.py    the pinned GGUF text models
    speech_models.py  the pinned Whisper models
"""

from omnia_infer.managed.pins.models.catalog import KINDS, MODES, ModelCatalog
from omnia_infer.managed.pins.models.model_pin import ModeBudget, ModeFit, ModelPin

__all__ = ["KINDS", "MODES", "ModeBudget", "ModeFit", "ModelCatalog", "ModelPin"]
