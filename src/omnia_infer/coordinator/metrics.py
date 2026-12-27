"""What serving records: the waits a request goes through, model loads, and placements; and,
read at each scrape, the load the gateway counts itself (D11).

Holds: ``ServingMetrics`` (the serving layer's instruments on one registry), ``RefMeter`` (one
model in one mode recording into them, injected into its pool and replicas),
``RouteTableMetrics`` (the route table's watches), ``QuotaLeaseMetrics`` (the quota ledger's
leases to remote gateways), ``KvMetrics`` (the KV events applied, and the index's size) and
``CalibrationMetrics`` (the speed calibrations run).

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

Made on first use only (0.17, D25, D26: a pool whose engines publish KV events), so a desktop's
``/metrics`` never changes:

    omnia_infer_router_prefix_blocks_total{model,mode,outcome}
                                                       matched | missed: the prompt's blocks the
                                                       chosen replica's engine holds (its own index)
    omnia_infer_router_tokenize_total{model,outcome}   ok | timeout | error | refused | unread:
                                                       the engine asked for a prompt's tokens;
                                                       since 0.19 (D31) also local_ok |
                                                       local_partial | local_unsupported |
                                                       local_busy | local_timeout | local_error
                                                       | local_mismatch: a tokenizer lane's
    omnia_infer_router_tokenize_seconds{model}         asking it (or a lane), until its answer
    omnia_infer_tokenizer_tokens_total{model,source}   cached | encoded: a lane's tokens, taken
                                                       from its PrefixStore or encoded (0.19)
    omnia_infer_router_cached_tokens_total{model,source}
                                                       predicted | reported: cached prompt
                                                       tokens, the router's and the engine's,
                                                       counted together for one request
    omnia_infer_router_prompt_tokens_total{model}      that request's prompt tokens (reported)

``KvMetrics``, made at the first KV event (``KvFeed``):

    omnia_infer_kv_events_total{model,kind}            stored | removed | cleared | reset | dropped
                                                       | unknown: the events applied, by kind
    omnia_infer_kv_index_blocks{model}                 blocks the index holds now, every replica

``QuotaLeaseMetrics``, only where the quota ledger is served (``[tenants]`` with ``serve --agents
per-gpu``):

    omnia_infer_quota_leases_total{outcome}            granted | partial | refused
    omnia_infer_quota_slots_held{tenant}               concurrency slots gateways hold now
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, Optional

from omnia_infer.core.telemetry import Histogram, MetricRegistry

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.coordinator.model_manager import Occupancy
    from omnia_infer.coordinator.publisher import RoutePublisher
    from omnia_infer.coordinator.quota.ledger import QuotaLedger


#: A histogram of sub-millisecond to sub-second steps (a tokenize call's 100 ms bound).
_FAST = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0)
#: The families made on first use: name -> (kind, help, labels).
_LAZY: Mapping[str, tuple[str, str, tuple[str, ...]]] = {
    "omnia_infer_router_prefix_blocks_total": (
        "counter", "Prompt blocks the chosen replica's engine held (matched) or not (missed), "
        "from its own KV events.", ("model", "mode", "outcome")),
    "omnia_infer_router_tokenize_total": (
        "counter", "Prompts the router asked an engine to tokenise, by outcome.",
        ("model", "outcome")),
    "omnia_infer_router_tokenize_seconds": (
        "histogram", "Seconds an engine took to tokenise a prompt for the router.", ("model",)),
    "omnia_infer_tokenizer_tokens_total": (
        "counter", "Prompt tokens the routing process's tokenizer lanes took from their prefix "
        "store (cached) or encoded (encoded).", ("model", "source")),
    "omnia_infer_router_cached_tokens_total": (
        "counter", "Cached prompt tokens of the requests whose engine reported them: as the "
        "router predicted (predicted) and as the engine reported (reported).",
        ("model", "source")),
    "omnia_infer_router_prompt_tokens_total": (
        "counter", "Prompt tokens of the requests counted in "
        "omnia_infer_router_cached_tokens_total.", ("model",)),
}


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
        #: The families made on first use, by name.
        self._lazy: dict[str, Any] = {}
        #: Every source of KV index sizes (:meth:`kv`), summed into one family.
        self._kv_sizes: list[Callable[[], Iterable[tuple[str, int]]]] = []
        self._kv: Optional[KvMetrics] = None

    def kv(self, sizes: Callable[[], Iterable[tuple[str, int]]]) -> KvMetrics:
        """The one :class:`KvMetrics` of this registry, ``sizes()`` added to what its gauge
        reads: two managers on one registry share it, never a duplicate metric."""
        self._kv_sizes.append(sizes)
        if self._kv is None:
            self._kv = KvMetrics(self.registry, self._all_kv_sizes)
        return self._kv

    def _all_kv_sizes(self) -> list[tuple[str, int]]:
        totals: dict[str, int] = {}
        for sizes in self._kv_sizes:
            for model, count in sizes():
                totals[model] = totals.get(model, 0) + count
        return sorted(totals.items())

    def lazy(self, name: str) -> Any:
        """The family ``name`` (one of :data:`_LAZY`), made at its first use."""
        family = self._lazy.get(name)
        if family is None:
            kind, help_text, labels = _LAZY[name]
            family = self._lazy[name] = (
                self.registry.counter(name, help_text, labels) if kind == "counter"
                else self.registry.histogram(name, help_text, labels, buckets=_FAST))
        return family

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
        :class:`~omnia_infer.coordinator.model_manager.ModelManager` records too, with no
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

    def prefix_blocks(self, matched: int, missed: int) -> None:
        """The chosen replica's engine holds ``matched`` of a prompt's blocks as a leading run,
        and not the ``missed`` others; a count of 0 adds nothing."""
        for outcome, count in (("matched", matched), ("missed", missed)):
            if count:
                self._metrics.lazy("omnia_infer_router_prefix_blocks_total").inc(
                    count, model=self.model, mode=self.mode, outcome=outcome)

    def tokenized(self, outcome: str, seconds: float) -> None:
        """The engine was asked for a prompt's tokens: ``ok``, ``timeout``, ``error``,
        ``refused`` or ``unread``; or a tokenizer lane, ``local_*`` (0.19); after
        ``seconds``."""
        self._metrics.lazy("omnia_infer_router_tokenize_total").inc(model=self.model,
                                                                    outcome=outcome)
        self._metrics.lazy("omnia_infer_router_tokenize_seconds").observe(seconds,
                                                                          model=self.model)

    def tokens(self, cached: int, encoded: int) -> None:
        """A tokenizer lane's answer: tokens from its PrefixStore, and tokens it encoded."""
        family = self._metrics.lazy("omnia_infer_tokenizer_tokens_total")
        family.inc(cached, model=self.model, source="cached")
        family.inc(encoded, model=self.model, source="encoded")

    def cached_tokens(self, predicted: int, reported: int, prompt: int) -> None:
        """One request's cached prompt tokens, as the router predicted them and as the engine
        reported them, and its prompt tokens."""
        cached = self._metrics.lazy("omnia_infer_router_cached_tokens_total")
        cached.inc(predicted, model=self.model, source="predicted")
        cached.inc(reported, model=self.model, source="reported")
        self._metrics.lazy("omnia_infer_router_prompt_tokens_total").inc(prompt,
                                                                         model=self.model)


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


class KvMetrics:
    """The KV events applied to the routers' indexes, and their size: made at the first event
    (``record``), so a server whose engines publish none never shows them."""

    def __init__(self, registry: MetricRegistry,
                 sizes: Callable[[], Iterable[tuple[str, int]]]) -> None:
        """``sizes()``: each model's blocks held now, read at each scrape."""
        self._registry = registry
        self._sizes = sizes
        self._events = None

    def record(self, model: str, kind: str, count: int = 1) -> None:
        """``count`` events of ``kind`` applied for ``model`` (0 adds nothing)."""
        if not count:
            return
        if self._events is None:
            self._events = self._registry.counter(
                "omnia_infer_kv_events_total", "KV events applied to the routers' indexes, by "
                "kind.", ("model", "kind"))
            self._registry.gauge("omnia_infer_kv_index_blocks", "KV blocks the routers' "
                                 "indexes hold now, every replica of a model.", ("model",),
                                 lambda: [({"model": m}, float(n)) for m, n in self._sizes()])
        self._events.inc(count, model=model, kind=kind)


class CalibrationMetrics:
    """The speed calibrations this server ran (1.1, D40)."""

    def __init__(self, registry: MetricRegistry) -> None:
        self.registry = registry
        self._calibrations = registry.counter(
            "omnia_infer_calibrations_total", "Speed calibrations run, by outcome.",
            ("engine", "mode", "outcome"))

    def calibrated(self, engine: str, mode: str, outcome: str) -> None:
        """One calibration ended: ``measured``, ``skipped``, ``failed`` or ``timeout``."""
        self._calibrations.inc(engine=engine, mode=mode, outcome=outcome)
