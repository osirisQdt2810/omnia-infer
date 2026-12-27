"""What THIS server offers, from the catalog.

    backend_resolver.py  BackendResolver, ModelOffer, NoVariantForMode: which engine serves a
                         model in a mode here (D6) — the one place prepare/fetch/pick all ask
    availability.py      AvailabilityResolver, Availability, AvailabilityResult:
                         available | blocked | no_build | filtered
    model_filter.py      ModelFilter: OMNIA_INFER_MODELS / [catalog] models (D8)
    recommender.py       Recommender, ModeBudget, HostMemory: recommended + default per kind × mode
    speed.py             SpeedEstimator, SpeedEstimate, Roofline: how fast a text model runs
                         here, estimated then calibrated (1.1, D40)
"""

from omnia_infer.library.catalog.offer.availability import (
    Availability,
    AvailabilityResolver,
    AvailabilityResult,
)
from omnia_infer.library.catalog.offer.backend_resolver import (
    BackendResolver,
    ModelOffer,
    NoVariantForMode,
)
from omnia_infer.library.catalog.offer.model_filter import ModelFilter
from omnia_infer.library.catalog.offer.recommender import HostMemory, ModeBudget, Recommender
from omnia_infer.library.catalog.offer.speed.estimator import (
    Roofline,
    SpeedEstimate,
    SpeedEstimator,
)

__all__ = ["Availability", "AvailabilityResolver", "AvailabilityResult", "BackendResolver",
           "HostMemory", "ModeBudget", "ModelFilter", "ModelOffer", "NoVariantForMode",
           "Recommender", "Roofline", "SpeedEstimate", "SpeedEstimator"]
