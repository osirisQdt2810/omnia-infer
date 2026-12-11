"""What serving records: the waits a request goes through, model loads, and placements; and,
read at each scrape, the load the gateway counts itself (D11).

Holds: ``ServingMetrics`` (the serving layer's instruments on one registry), ``RefMeter`` (one
model in one mode recording into them, injected into its pool and replicas),
``RouteTableMetrics`` (the route table's watches) and ``QuotaLeaseMetrics`` (the quota ledger's
leases to remote gateways).

    omnia_infer_queue_wait_seconds{model,mode,stage}   door | load | slot
    omnia_infer_loads_total{model,mode,outcome}        ok | out_of_memory | failed | cancelled
    omnia_infer_load_seconds{model,mode}               successful loads, launch to healthy
    omnia_infer_placements_total{probe,step}           cpu | best_fit | new_gpu | after_unload |
                                                       offload | after_drain (placement's a-e)
    omnia_infer_placement_wait_seconds{probe}          asking for a seat to getting one
    omnia_infer_requests_in_flight{model,mode}         read at each scrape
    omnia_infer_requests_waiting{model,mode}           queued, waiting for a start, or held
    omnia_infer_replicas{model,mode,state}             running | starting
    omnia_infer_router_picks_total{model,mode,reason}  only | room | tie | <filter> | <scorer> |
                                                       <picker> (several replicas only)
    omnia_infer_router_prefix_chunks_total{model,mode,outcome}
                                                       matched | missed: the router's predicted
                                                       prefix hits; ratio = matched / (matched
                                                       + missed)
    omnia_infer_router_saturated_total{model,mode,action}
                                                       shadow | refused

``RouteTableMetrics``, only where the route table is served (``serve --agents per-gpu``):

    omnia_infer_route_table_watches_total{outcome}     changed | unchanged: watches answered
    omnia_infer_route_table_watchers                   watches waiting now
    omnia_infer_route_table_version                    the last version published

``QuotaLeaseMetrics``, only where the quota ledger is served (``[tenants]`` with ``serve --agents
per-gpu``):

    omnia_infer_quota_leases_total{outcome}            granted | partial | refused
    omnia_infer_quota_slots_held{tenant}               concurrency slots gateways hold now
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterable, Iterator

from omnia_infer.core.telemetry import Histogram, MetricRegistry

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.inference.serving.ledger import QuotaLedger
    from omnia_infer.inference.serving.model_manager import Occupancy
    from omnia_infer.inference.serving.publisher import RoutePublisher


class ServingMetrics:
    """The serving layer's instruments, made once on ``registry``."""

    def __init__(self, registry: MetricRegistry) -> None:
        self.registry = registry
        self.queue_wait = registry.histogram(
            "omnia_infer_queue_wait_seconds", "Seconds a request waited before it was sent: at "
            "a draining pool's door, for its replica to load, or for a free slot.",
            ("model", "mode", "stage"))
        self.loads = registry.counter(
            "omnia_infer_loads_total", "Replica starts, by how they ended.",
            ("model", "mode", "outcome"))
        self.load_seconds = registry.histogram(
            "omnia_infer_load_seconds", "Seconds a successful start took, launch to healthy.",
            ("model", "mode"), buckets=Histogram.LOADS)
        self.placements = registry.counter(
            "omnia_infer_placements_total", "Seats found for a starting replica, by the step "
            "that found it.", ("probe", "step"))
        self.placement_wait = registry.histogram(
            "omnia_infer_placement_wait_seconds", "Seconds from asking for a seat to getting "
            "one.", ("probe",))
        self.router_picks = registry.counter(
            "omnia_infer_router_picks_total", "Replicas the router chose, by the reason that "
            "decided.", ("model", "mode", "reason"))
        self.router_prefix = registry.counter(
            "omnia_infer_router_prefix_chunks_total", "Prompt chunks the router predicted "
            "cached (matched) or not (missed) on the replica it chose.",
            ("model", "mode", "outcome"))
        self.router_saturated = registry.counter(
            "omnia_infer_router_saturated_total", "Routes that found every replica saturated: "
            "counted only (shadow), or refused with 429.", ("model", "mode", "action"))
        #: What :meth:`track` was given: every source the load gauges read, in order.
        self._occupancies: list[Callable[[], Iterable["Occupancy"]]] = []

    def for_ref(self, ref: "ModelRef") -> RefMeter:
        """The meter ``ref``'s pool and replicas record into."""
        return RefMeter(self, ref.id, ref.mode.value)

    def placed(self, probe: str, step: str, seconds: float) -> None:
        """A seat was found by ``step`` on ``probe``'s devices after ``seconds``."""
        self.placements.inc(probe=probe, step=step)
        self.placement_wait.observe(seconds, probe=probe)

    def track(self, occupancy: Callable[[], Iterable["Occupancy"]]) -> None:
        """Render the gateway's own load from ``occupancy()``, read at each scrape. Each
        source tracked adds to the same gauges (made at the first): two managers on one
        ``ServingMetrics`` are summed, never a duplicate metric."""
        self._occupancies.append(occupancy)
        if len(self._occupancies) > 1:
            return

        def rows(field: str):
            return lambda: [({"model": o.ref.id, "mode": o.ref.mode.value}, getattr(o, field))
                            for o in self._occupied()]

        def replicas():
            return [({"model": o.ref.id, "mode": o.ref.mode.value, "state": state},
                     getattr(o, state))
                    for o in self._occupied() for state in ("running", "starting")]

        self.registry.gauge("omnia_infer_requests_in_flight", "Requests being served now.",
                            ("model", "mode"), rows("in_flight"))
        self.registry.gauge("omnia_infer_requests_waiting", "Requests waiting now: for a slot, "
                            "for their replica to start, or at a draining pool's door.",
                            ("model", "mode"), rows("waiting"))
        self.registry.gauge("omnia_infer_replicas", "Replicas, by state.",
                            ("model", "mode", "state"), replicas)

    def _occupied(self) -> Iterator["Occupancy"]:
        for occupancy in self._occupancies:
            yield from occupancy()


class RefMeter:
    """One model in one mode, recording into :class:`ServingMetrics`."""

    def __init__(self, metrics: ServingMetrics, model: str, mode: str) -> None:
        self._metrics = metrics
        self.model = model
        self.mode = mode

    @classmethod
    def detached(cls, model_id: str) -> RefMeter:
        """A meter recording into a registry nobody renders: a pool or replica built outside a
        :class:`~omnia_infer.inference.serving.model_manager.ModelManager` records too, with no
        check for a missing meter anywhere."""
        return cls(ServingMetrics(MetricRegistry()), model_id, "")

    def waited(self, stage: str, seconds: float) -> None:
        """A request waited ``seconds`` at ``stage`` (``door``, ``load`` or ``slot``)."""
        self._metrics.queue_wait.observe(seconds, model=self.model, mode=self.mode, stage=stage)

    def loaded(self, outcome: str, seconds: float) -> None:
        """A start ended with ``outcome`` after ``seconds``; only a successful one is timed."""
        self._metrics.loads.inc(model=self.model, mode=self.mode, outcome=outcome)
        if outcome == "ok":
            self._metrics.load_seconds.observe(seconds, model=self.model, mode=self.mode)

    def routed(self, reason: str) -> None:
        """The router chose a replica; ``reason`` decided it."""
        self._metrics.router_picks.inc(model=self.model, mode=self.mode, reason=reason)

    def prefix_chunks(self, matched: int, missed: int) -> None:
        """The router predicted ``matched`` of a prompt's chunks cached on the replica it
        chose, and ``missed`` not; a count of 0 adds nothing."""
        for outcome, count in (("matched", matched), ("missed", missed)):
            if count:
                self._metrics.router_prefix.inc(count, model=self.model, mode=self.mode,
                                                outcome=outcome)

    def saturated(self, action: str) -> None:
        """Every replica was saturated: ``shadow`` (counted only) or ``refused``."""
        self._metrics.router_saturated.inc(model=self.model, mode=self.mode, action=action)


class RouteTableMetrics:
    """The route table's watches, on ``registry``: made only where ``Watch`` is served, so a
    desktop's ``/metrics`` never changes."""

    def __init__(self, registry: MetricRegistry, publisher: "RoutePublisher") -> None:
        self._watches = registry.counter(
            "omnia_infer_route_table_watches_total", "Route table watches answered: with a "
            "newer table (changed), or the same one after the wait (unchanged).", ("outcome",))
        registry.gauge("omnia_infer_route_table_watchers", "Route table watches waiting now.",
                       (), lambda: [({}, publisher.watchers)])
        registry.gauge("omnia_infer_route_table_version", "The route table's last version "
                       "published.", (), lambda: [({}, publisher.version)])
        publisher.on_answer = self.answered

    def answered(self, changed: bool) -> None:
        """A watch was answered: ``changed``, with a newer table than the reader's."""
        self._watches.inc(outcome="changed" if changed else "unchanged")


class QuotaLeaseMetrics:
    """The quota ledger's leases, on ``registry``: made only where ``Lease`` is served."""

    def __init__(self, registry: MetricRegistry, ledger: "QuotaLedger") -> None:
        self._leases = registry.counter(
            "omnia_infer_quota_leases_total", "Quota leases that wanted an allowance, by "
            "outcome: granted in full, in part, or refused.", ("outcome",))
        registry.gauge("omnia_infer_quota_slots_held", "Concurrency slots gateways hold now, "
                       "by tenant.", ("tenant",),
                       lambda: [({"tenant": t}, float(ledger.view(t)["slots_held"]))
                                for t in ledger.tenants()])
        ledger.on_lease = self.leased

    def leased(self, outcome: str) -> None:
        self._leases.inc(outcome=outcome)
