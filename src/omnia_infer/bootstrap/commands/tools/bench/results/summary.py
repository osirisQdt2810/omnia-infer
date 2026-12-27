"""What a run measured, summed up: latencies by percentile, throughput and goodput.

Holds: ``Percentiles`` (p50, p90, p99 and mean, linearly interpolated), ``BenchSummary`` and
``Overhead`` (what a gateway adds over its baseline, two runs of one plan).

    TTFT        send to the first token
    TPOT        (end - first token) / (tokens - 1), per request
    ITL         the gaps between consecutive tokens, over every request
    E2E         send to the end of the reply
    wall time   the first measured send to the last end
    throughput  output tokens, and successful requests, per wall-time second
    goodput     requests meeting every SLO given, per wall-time second (only with an SLO)
    cache hit   the engine's cached prompt tokens over the prompt tokens, of the requests
                whose usage says them (``cache_hit_rate``, left out when none does)
"""

from __future__ import annotations

import collections
import dataclasses
import math
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from omnia_infer.bootstrap.commands.tools.bench.load.runner import BenchResult
    from omnia_infer.bootstrap.commands.tools.bench.plan import Slo


class Percentiles:
    QUANTILES = (("p50", 50), ("p90", 90), ("p99", 99))

    @classmethod
    def of(cls, values: Sequence[float]) -> dict[str, Optional[float]]:
        """``values``' p50, p90, p99 and mean, each rounded to 3 decimals; None for none."""
        ordered = sorted(values)
        if not ordered:
            return {name: None for name, _q in cls.QUANTILES} | {"mean": None}
        out = {name: round(cls._at(ordered, q), 3) for name, q in cls.QUANTILES}
        out["mean"] = round(sum(ordered) / len(ordered), 3)
        return out

    @staticmethod
    def _at(ordered: Sequence[float], quantile: float) -> float:
        rank = quantile / 100 * (len(ordered) - 1)
        low, high = math.floor(rank), math.ceil(rank)
        return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


class BenchSummary:
    """One run's numbers; :meth:`to_json` is its ``summary`` line, :meth:`text` its table."""

    def __init__(self, *, completed: int, failed: int, errors: dict[str, int],
                 duration_s: float, ttft: list[float], tpot: list[float], itl: list[float],
                 e2e: list[float], output_tokens: int, slo: "Slo", slo_met: int,
                 interrupted: bool, cache_hit_rate: Optional[float] = None) -> None:
        self.completed = completed
        self.failed = failed
        self.errors = errors
        self.duration_s = duration_s
        self.ttft, self.tpot, self.itl, self.e2e = ttft, tpot, itl, e2e
        self.output_tokens = output_tokens
        self.slo = slo
        self.slo_met = slo_met
        self.interrupted = interrupted
        self.cache_hit_rate = cache_hit_rate

    @classmethod
    def of(cls, result: "BenchResult", slo: "Slo") -> BenchSummary:
        timings = result.timings
        ok = [t for t in timings if t.ok]
        errors = collections.Counter(t.error for t in timings if not t.ok)
        if timings:
            wall = max(t.ended for t in timings) - min(t.started for t in timings)
        else:
            wall = result.ended - result.started
        return cls(completed=len(ok), failed=len(timings) - len(ok),
                   errors=dict(sorted(errors.items())), duration_s=wall,
                   ttft=[t.ttft * 1000 for t in ok if t.ttft is not None],
                   tpot=[t.tpot * 1000 for t in ok if t.tpot is not None],
                   itl=[gap * 1000 for t in ok for gap in t.gaps],
                   e2e=[t.e2e * 1000 for t in ok],
                   output_tokens=sum(t.output_tokens for t in ok), slo=slo,
                   slo_met=sum(1 for t in ok if slo.met(t)), interrupted=result.interrupted,
                   cache_hit_rate=cls._hit_rate(ok))

    @staticmethod
    def _hit_rate(ok) -> Optional[float]:
        said = [t for t in ok if t.cached_tokens is not None and t.prompt_tokens]
        prompt = sum(t.prompt_tokens for t in said)
        return round(sum(t.cached_tokens for t in said) / prompt, 4) if prompt else None

    def _per_second(self, count: float) -> float:
        return round(count / self.duration_s, 3) if self.duration_s > 0 else 0.0

    def to_json(self) -> dict:
        goodput = None
        if self.slo.given():
            goodput = {"requests_per_s": self._per_second(self.slo_met),
                       "slo_met": self.slo_met, "slo": self.slo.to_json()}
        out = {"requests": {"completed": self.completed, "failed": self.failed,
                             "errors": self.errors},
                "duration_s": round(self.duration_s, 3),
                "output_tokens": self.output_tokens,
                "ttft_ms": Percentiles.of(self.ttft), "tpot_ms": Percentiles.of(self.tpot),
                "itl_ms": Percentiles.of(self.itl), "e2e_ms": Percentiles.of(self.e2e),
                "throughput": {"output_tokens_per_s": self._per_second(self.output_tokens),
                               "requests_per_s": self._per_second(self.completed)},
                "goodput": goodput, "interrupted": self.interrupted}
        if self.cache_hit_rate is not None:  # only when the engine says: older lines unchanged
            out["cache_hit_rate"] = self.cache_hit_rate
        return out

    def text(self) -> str:
        """A table for a person: the counts, the latencies, the rates."""
        data = self.to_json()
        lines = [f"requests   {self.completed} completed, {self.failed} failed"
                 f"{' (interrupted)' if self.interrupted else ''} in {self.duration_s:.2f} s",
                 f"{'':11}{'p50':>10}{'p90':>10}{'p99':>10}{'mean':>10}"]
        for name, key in (("TTFT ms", "ttft_ms"), ("TPOT ms", "tpot_ms"), ("ITL ms", "itl_ms"),
                          ("E2E ms", "e2e_ms")):
            row = data[key]
            cells = "".join(f"{'-' if row[q] is None else f'{row[q]:.1f}':>10}"
                            for q in ("p50", "p90", "p99", "mean"))
            lines.append(f"{name:<11}{cells}")
        rate = data["throughput"]
        lines.append(f"throughput {rate['output_tokens_per_s']:.1f} tok/s, "
                     f"{rate['requests_per_s']:.2f} req/s")
        if data["goodput"] is not None:
            bounds = ", ".join(f"{label} <= {value:g} ms" for label, value in
                               (("TTFT", self.slo.ttft_ms), ("TPOT", self.slo.tpot_ms))
                               if value is not None)
            lines.append(f"goodput    {data['goodput']['requests_per_s']:.2f} req/s "
                         f"({self.slo_met}/{self.completed} met {bounds})")
        if self.cache_hit_rate is not None:
            lines.append(f"cache hit  {self.cache_hit_rate:.1%} of the prompt tokens")
        if self.errors:
            lines.append("errors     " + ", ".join(f"{code} {n}"
                                                   for code, n in self.errors.items()))
        return "\n".join(lines)


@dataclasses.dataclass(frozen=True)
class Overhead:
    """What a gateway adds to the latency of the endpoint behind it (``bench --baseline-url``):
    its run's percentiles less the baseline's, in ms. The trigger (§6.13: a gateway step worth
    a process of its own) is met when the added p99 TTFT is over ``max(10 ms, 5 %)`` of the
    gateway's p99 TTFT."""

    ttft_p50_ms: float
    ttft_p99_ms: float
    e2e_p99_ms: float
    #: The added p99 TTFT as a share of the gateway's own p99 TTFT.
    share_of_p99_ttft: float
    trigger_met: bool

    #: The trigger's floor (ms) and share.
    FLOOR_MS = 10.0
    SHARE = 0.05

    @classmethod
    def of(cls, baseline: BenchSummary, gateway: BenchSummary) -> Overhead:
        """Raises ValueError: a run with no TTFT or E2E measured."""
        if not (baseline.ttft and gateway.ttft and baseline.e2e and gateway.e2e):
            raise ValueError("both runs need a successful request to compare")
        ttft_base, ttft_gate = Percentiles.of(baseline.ttft), Percentiles.of(gateway.ttft)
        e2e_base, e2e_gate = Percentiles.of(baseline.e2e), Percentiles.of(gateway.e2e)
        added_p99 = ttft_gate["p99"] - ttft_base["p99"]
        share = added_p99 / ttft_gate["p99"] if ttft_gate["p99"] > 0 else 0.0
        return cls(round(ttft_gate["p50"] - ttft_base["p50"], 3), round(added_p99, 3),
                   round(e2e_gate["p99"] - e2e_base["p99"], 3), round(share, 4),
                   added_p99 > max(cls.FLOOR_MS, cls.SHARE * ttft_gate["p99"]))

    def to_json(self) -> dict:
        return dataclasses.asdict(self)

    def text(self) -> str:
        return (f"overhead   TTFT +{self.ttft_p50_ms:.2f} ms p50, +{self.ttft_p99_ms:.2f} ms p99 "
                f"({self.share_of_p99_ttft:.1%} of p99), E2E +{self.e2e_p99_ms:.2f} ms p99; "
                f"trigger {'met' if self.trigger_met else 'not met'}")
