"""What THIS server offers, from the catalog.

    backend_resolver.py  BackendResolver: (model, mode, Environment) -> ModelVariant;
                         catalog order, then the operator's [backends] override (D6)
    availability.py       AvailabilityResolver: -> available | blocked | no_build | filtered
    model_filter.py       ModelFilter: OMNIA_INFER_MODELS / [catalog] models (D8)
    recommender.py        Recommender + ModeBudget: recommended + default per kind × mode
    host_memory.py        HostMemory (moved from managed/modes)
"""

from omnia_infer.catalog.offer.availability import Availability, AvailabilityResolver
from omnia_infer.catalog.offer.backend_resolver import BackendResolver
from omnia_infer.catalog.offer.host_memory import HostMemory
from omnia_infer.catalog.offer.model_filter import ModelFilter
from omnia_infer.catalog.offer.recommender import ModeBudget, Recommender

__all__ = ["Availability", "AvailabilityResolver", "BackendResolver", "HostMemory", "ModeBudget",
           "ModelFilter", "Recommender"]
