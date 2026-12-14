"""``RouteChooser``: one model's choice of a replica over its route-table row (D20, D21).

The row says which replicas there are (in order: ties go to the first), which are READY, and
the routing profile; the gateway's own counts (D11) say how loaded each one is. With no profile
(a pool that runs one replica) the least loaded is chosen, ties to the first, and nothing is
recorded; else the profile's :class:`~omnia_infer.inference.serving.routing.router.Router`
chooses, so a decision is the same whichever process makes it. The router (its affinity memory
and saturation detector) is rebuilt only when the profile changes, and the memory is kept. A
profile naming a plugin this reader does not know (a newer coordinator) falls back to the
default profile, with one warning.

Holds: ``ReplicaCount`` (one replica as the gateway counts it) and ``RouteChooser``.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Mapping, Optional

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.inference.serving.routing.affinity import AffinityMemory
from omnia_infer.inference.serving.routing.base import Candidate, RouteMeter
from omnia_infer.inference.serving.routing.kv_index import BlockIndex
from omnia_infer.inference.serving.routing.request import RouteRequest
from omnia_infer.inference.serving.routing.router import Router
from omnia_infer.inference.serving.routing.table.routes import (
    ModelRoutes,
    RouteProfile,
    RouteState,
)

_LOG = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ReplicaCount:
    """One replica as the gateway counts it (D11): its load (in flight, waiting for a slot,
    streams still relayed), requests waiting for a slot, and whether its waiting room is
    full."""

    load: int
    waiting: int
    queue_full: bool = False


class RouteChooser:
    """Synchronous: a choice never awaits, so it is atomic on the event loop."""

    def __init__(self, *, model: str = "", kv: Optional[BlockIndex] = None) -> None:
        """``kv``: the pool's KV block index (None: the pure ``KvBlockIndex``)."""
        self.model = model
        #: Profiles that could not be built, so the default profile chose instead.
        self.fallbacks = 0
        self._memory = AffinityMemory(kv=kv)
        self._profile: Optional[RouteProfile] = None
        self._router: Optional[Router] = None

    @staticmethod
    def reads_body(routes: Optional[ModelRoutes]) -> bool:
        """Whether a choice over ``routes`` reads the request's body: it has a profile."""
        return routes is not None and routes.profile is not None

    @staticmethod
    def read(body: bytes, headers: Mapping[str, str]) -> RouteRequest:
        """What a choice reads of a request (:meth:`RouteRequest.of`); never raises."""
        return RouteRequest.of(body, headers)

    @property
    def memory(self) -> AffinityMemory:
        """What was sent where: kept across every router it builds."""
        return self._memory

    @property
    def router(self) -> Optional[Router]:
        """The router of the last profile chosen with; None before one."""
        return self._router

    def choose(self, routes: ModelRoutes, counts: Mapping[str, ReplicaCount],
               request: RouteRequest, meter: RouteMeter) -> Optional[str]:
        """The key of the replica ``request`` goes to; None when the row drains or no READY
        replica of it is in ``counts`` (the caller starts one).

        Raises:
            Saturated: the profile enforces saturation, and every replica has too many
                requests waiting.
        """
        if routes.draining:
            return None
        keys = [r.key for r in routes.replicas
                if r.state is RouteState.READY and r.key in counts]
        if not keys:
            return None
        if routes.profile is None:
            loads = [counts[key].load for key in keys]
            return keys[loads.index(min(loads))]
        limit = routes.limits.sequence_limit or 1
        gauges = {r.key: r.gauges for r in routes.replicas if r.gauges is not None}
        candidates = [Candidate(key, counts[key].load, counts[key].waiting, limit,
                                queue_full=counts[key].queue_full,
                                kv_usage=gauges[key].kv_usage if key in gauges else None)
                      for key in keys]
        return self._router_for(routes.profile).route(request, candidates, meter)

    def _router_for(self, profile: RouteProfile) -> Router:
        if self._router is None or profile != self._profile:
            self._router = self._build(profile)
            self._router.memory = self._memory
            self._profile = profile
        return self._router

    def _build(self, profile: RouteProfile) -> Router:
        try:
            return Router.from_settings(profile.settings(), model=self.model)
        except ConfigError as exc:
            self.fallbacks += 1
            _LOG.warning("[%s] the route table's profile cannot be built here (%s); the default "
                         "profile chooses instead", self.model, exc)
            return Router.from_settings(RoutingSettings(), model=self.model)
