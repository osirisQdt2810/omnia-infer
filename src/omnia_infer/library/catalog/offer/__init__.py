"""What THIS server offers, from the catalog.

    backend_resolver.py  BackendResolver, ModelOffer, NoVariantForMode: which engine serves a model
                         in a mode here (D6) — the one place prepare/fetch/pick all ask
    availability.py      AvailabilityResolver, Availability, AvailabilityResult: available | blocked
                         | no_build | filtered
    model_filter.py      ModelFilter: OMNIA_INFER_MODELS / [catalog] models (D8)
    recommender.py       Recommender, ModeBudget, HostMemory: recommended + default per kind × mode
    speed/               How fast a model will be here, before it is downloaded.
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
