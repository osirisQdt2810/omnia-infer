"""``Router``: one pool's routing (§6.2, D6): filters, then weighted scorers, then a picker,
over the pool's running replicas, with the pool's affinity memory and saturation detector.

Every route counts the reason that decided it (``only``, ``room``, a filter, ``tie``, a scorer,
or the picker), the prefix chunks it predicts cached on the replica it chose, and a saturation; the
totals are logged at DEBUG, never the prompt or the session. Where the chosen replica's engine
streams its KV events (D25), it also counts the prompt's blocks that replica holds, predicts the
cached tokens (:attr:`Router.last_predicted_tokens`) and adds the prompt's blocks to that
replica as speculative entries, so a burst sharing a new prefix follows it before its engine
says it stored them.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

import omnia_infer.inference.serving.routing.filters  # noqa: F401 - registers every filter
import omnia_infer.inference.serving.routing.pickers  # noqa: F401 - registers every picker
import omnia_infer.inference.serving.routing.scorers  # noqa: F401 - registers every scorer
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.registry import Registry
from omnia_infer.inference.serving.routing.affinity import AffinityMemory
from omnia_infer.inference.serving.routing.base import (
    FILTERS,
    PICKERS,
    SCORERS,
    Candidate,
    Filter,
    Picker,
    RouteMeter,
    Scorer,
)
from omnia_infer.inference.serving.routing.request import RouteRequest
from omnia_infer.inference.serving.routing.saturation import Saturated, SaturationDetector
from omnia_infer.inference.serving.routing.scorers.prefix import PrefixScorer

if TYPE_CHECKING:
    from omnia_infer.core.home.tables import RoutingSettings

_LOG = logging.getLogger(__name__)
#: One scorer's column: the scorer, its weight, and its score of each candidate.
_Column = tuple[Scorer, float, list[float]]


class Router:
    """Synchronous: a route never awaits, so it is atomic on the event loop and its memory
    needs no lock."""

    def __init__(self, filters: Sequence[Filter], scorers: Sequence[tuple[Scorer, float]],
                 picker: Picker, detector: SaturationDetector, *,
                 memory: Optional[AffinityMemory] = None, model: str = "") -> None:
        """Raises ConfigError: ``picker`` uses scores and no scorer has a weight above 0."""
        self._filters = list(filters)
        self._scorers = [(scorer, float(weight)) for scorer, weight in scorers if weight > 0]
        if picker.uses_scores and not self._scorers:
            raise ConfigError(f"routing for {model!r}: the picker "
                              f"{picker.registry_name!r} needs a scorer with a weight above 0")
        self._picker = picker
        self.detector = detector
        self.memory = memory or AffinityMemory()
        self.model = model
        #: The prompt tokens the last route predicted cached on the replica it chose, from its
        #: engine's own index (D25); None when that route was not precise.
        self.last_predicted_tokens: Optional[int] = None

    @classmethod
    def from_settings(cls, settings: "RoutingSettings", *, model: str = "") -> Router:
        """Fresh plugin instances from the registries; a scorer of weight 0 is dropped.

        Raises:
            ConfigError: an unknown filter, scorer or picker (naming the known ones), or a
                picker that uses scores with no scorer weighted above 0.
        """
        built_filters = [cls._plugin(FILTERS, name, model) for name in settings.filters]
        built_scorers = [(cls._plugin(SCORERS, name, model, settings), weight)
                         for name, weight in settings.scorers]
        picker = cls._plugin(PICKERS, settings.picker, model)
        detector = SaturationDetector(settings.saturation, settings.saturation_waiting,
                                      model=model)
        return cls(built_filters, built_scorers, picker, detector, model=model)

    @staticmethod
    def _plugin(registry: Registry, name: str, model: str,
                settings: Optional["RoutingSettings"] = None):
        """A fresh ``name`` plugin; a scorer built for ``settings`` (``Scorer.of``)."""
        try:
            plugin = registry.get(name)
        except KeyError as exc:
            raise ConfigError(f"routing for {model!r}: {exc.args[0]}") from None
        return plugin.of(settings) if settings is not None else plugin()

    @staticmethod
    def read(body: bytes, headers: Mapping[str, str]) -> RouteRequest:
        """What a route reads of a request (:meth:`RouteRequest.of`); never raises."""
        return RouteRequest.of(body, headers)

    def route(self, request: RouteRequest, candidates: Sequence[Candidate],
              meter: RouteMeter) -> str:
        """The key of the candidate ``request`` goes to; the choice is remembered.

        Raises:
            Saturated: ``enforce``, and every candidate has too many requests waiting;
                nothing is remembered then.
            ValueError: there is no candidate.
        """
        if not candidates:
            raise ValueError("no replica to route to")
        self.memory.retain([c.key for c in candidates])
        verdict = self.detector.verdict(candidates)
        if verdict is not None:
            meter.saturated(verdict)
            if verdict == "refused":
                raise Saturated(f"every replica of {self.model!r} has "
                                f"{self.detector.waiting} or more requests waiting; try again "
                                "shortly")
        self.last_predicted_tokens = None
        chosen, reason, totals = self._choose(request, list(candidates))
        if request.chunks:
            matched = self.memory.prefixes.run(chosen.key, request.chunks)
            meter.prefix_chunks(matched, len(request.chunks) - matched)
        if PrefixScorer.precise(request, [chosen], self.memory):
            held, _value = self.memory.kv.run(chosen.key, request.blocks)
            meter.prefix_blocks(held, request.total_blocks - held)
            self.last_predicted_tokens = held * request.block_tokens
            self.memory.kv.speculate(chosen.key, request.blocks)
        meter.routed(reason)
        self.memory.remember(request, chosen.key)
        if _LOG.isEnabledFor(logging.DEBUG):
            _LOG.debug("[%s] routed to %s (%s); totals %s", self.model, chosen.key, reason,
                       [round(t, 3) for t in totals])
        return chosen.key

    def _choose(self, request: RouteRequest,
                candidates: list[Candidate]) -> tuple[Candidate, str, list[float]]:
        """The candidate, the reason that decided it, and the totals (none unless scored).

        Only the candidates with room in their waiting room take part, while any has: a
        request is refused (``queue_full``) only when every replica's room is full."""
        if len(candidates) == 1:
            return candidates[0], "only", []
        with_room = [c for c in candidates if not c.queue_full]
        if len(with_room) == 1:
            return with_room[0], "room", []
        candidates = with_room or candidates
        for stage in self._filters:
            kept = stage.keep(request, candidates, self.memory)
            if kept and len(kept) < len(candidates):  # one that keeps none is ignored
                candidates = kept
                if len(candidates) == 1:
                    return candidates[0], stage.registry_name, []
        if not self._picker.uses_scores:
            index = self._picker.pick([0.0] * len(candidates))
            return candidates[index], self._picker.registry_name, []
        columns: list[_Column] = [(scorer, weight, scorer.score(request, candidates, self.memory))
                                  for scorer, weight in self._scorers
                                  if not scorer.abstains(request, candidates, self.memory)]
        weights = sum(weight for _scorer, weight, _scores in columns)
        totals = [sum(weight * scores[i] for _scorer, weight, scores in columns) / weights
                  if columns else 0.0 for i in range(len(candidates))]
        index = self._picker.pick(totals)
        return candidates[index], self._reason(index, totals, columns), totals

    @staticmethod
    def _reason(winner: int, totals: list[float], columns: list[_Column]) -> str:
        """``tie`` when the runner-up scored as much; else the scorer whose weighted score
        set the winner furthest ahead of the runner-up."""
        runner_up = max((i for i in range(len(totals)) if i != winner),
                        key=lambda i: (totals[i], -i))
        if totals[runner_up] >= totals[winner]:
            return "tie"
        margin = max(columns, key=lambda c: c[1] * (c[2][winner] - c[2][runner_up]))
        return margin[0].registry_name
