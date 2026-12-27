"""``AvailabilityResolver``: the one place that decides available / blocked / no_build / filtered
(§2.4), used by ``ModelLibraryService`` and the 0.5 capability report alike.

Judged against CAPACITY, never current use: whether a model can ever run somewhere does not
change by the minute the way free memory does (momentary contention is ``Placement``'s job).

Since 1.1 a text variant with a ``cost`` is worth offering when it fits and its estimated speed
here (``SpeedEstimator``, D40) reaches ``VIABLE_TOKENS_PER_SECOND``; any other keeps its static
``ModeFit.viable``, and so does a text variant on a device nothing is known about.

Holds: ``Availability``, ``AvailabilityResult``, ``AvailabilityResolver``.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import TYPE_CHECKING, Optional

from omnia_infer.client.schemas.values import Mode
from omnia_infer.engines.registry import ENGINES
from omnia_infer.library.catalog.offer.recommender import HostMemory, Recommender

if TYPE_CHECKING:
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.library.catalog.models import ModelSpec
    from omnia_infer.library.catalog.offer.backend_resolver import BackendResolver
    from omnia_infer.library.catalog.offer.model_filter import ModelFilter
    from omnia_infer.library.catalog.offer.speed.estimator import SpeedEstimate, SpeedEstimator


class Availability(str, enum.Enum):
    AVAILABLE = "available"
    BLOCKED = "blocked"
    NO_BUILD = "no_build"
    FILTERED = "filtered"


@dataclasses.dataclass(frozen=True)
class AvailabilityResult:
    availability: Availability
    reason_code: str = ""
    reason: str = ""
    viable: bool = True
    needs_mib: int = 0
    #: The resolved engine's registry name, diagnostics only (D6).
    backend: str = ""
    #: How fast it runs here (a text variant with a ``cost``, 1.1); None where unknown.
    speed: Optional["SpeedEstimate"] = None


class AvailabilityResolver:
    def __init__(self, resolver: "BackendResolver",
                model_filter: Optional["ModelFilter"] = None,
                speeds: Optional["SpeedEstimator"] = None) -> None:
        """``speeds``: the estimator a text model's speed comes from (None: none estimated,
        every model's ``ModeFit.viable`` decides, as before 1.1)."""
        self._resolver = resolver
        self._filter = model_filter
        self._speeds = speeds

    def resolve(self, model: "ModelSpec", mode: Mode, env: "Environment") -> AvailabilityResult:
        if self._filter is not None and not self._filter.offered(model, mode):
            return AvailabilityResult(Availability.FILTERED)
        declared = [v for v in model.variants if mode in v.modes
                   and any(env.platform.matches(p) for p in v.platforms)]
        if not declared:
            return AvailabilityResult(Availability.NO_BUILD, reason_code="no_build",
                                      reason="no build of this for this machine")
        variant = self._resolver.variant(model, mode, env)
        if variant is None:
            # Every declared variant's engine refused this platform/mode: report the last one's
            # reason (they are normally all the same machine-level fact: glibc, a driver...). A
            # genuine no_build (no engine has a build row at all here) is reported as such, not
            # as "blocked" — nothing on this machine would change it.
            last = ENGINES.get(declared[-1].engine)().support(mode, env)
            if last.reason_code == "no_build":
                return AvailabilityResult(Availability.NO_BUILD, reason_code="no_build",
                                          reason=last.reason)
            return AvailabilityResult(Availability.BLOCKED, reason_code=last.reason_code
                                      or "blocked", reason=last.reason or "blocked on this "
                                      "machine", viable=False,
                                      needs_mib=declared[-1].needs(mode).needs_mib)
        fit = variant.needs(mode)
        support = ENGINES.get(variant.engine)().support(mode, env)
        budget = HostMemory.budget(env, mode)
        fits = Recommender.fits(fit, budget)
        speed = (self._speeds.estimate(variant, mode, env) if self._speeds is not None
                 else None)
        fast = self._speeds.viable(speed) if speed is not None else fit.viable
        viable = support.viable and fast and fits is not False
        if viable:
            return AvailabilityResult(Availability.AVAILABLE, viable=True,
                                      needs_mib=fit.needs_mib, backend=support.backend,
                                      speed=speed)
        if not support.viable:
            reason, reason_code = support.reason, support.reason_code
        elif not fast and speed is not None:
            reason = f"too slow here (about {speed.tokens_per_second:g} tokens/s)"
            reason_code = "not_viable"
        elif not fast:
            reason, reason_code = fit.speed_hint or "too slow here", "not_viable"
        else:
            device_word = "this GPU" if budget.runs_on == "gpu" else "this computer"
            reason = (f"needs {fit.needs_mib} MiB, {device_word} can give "
                      f"{budget.mib if budget.mib is not None else 'an unknown amount of'} MiB")
            reason_code = "insufficient_memory"
        return AvailabilityResult(Availability.BLOCKED, reason_code=reason_code, reason=reason,
                                  viable=False, needs_mib=fit.needs_mib, backend=support.backend,
                                  speed=speed)
