"""What one benchmark run is asked to do, checked before anything is sent.

Holds: ``Slo`` (the latency a request must meet to count toward goodput) and ``BenchPlan`` (the
endpoint, the model, the load and the request body).
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from omnia_infer.bootstrap.commands.tools.bench.load.timing import RequestTiming

#: A prompt with a long answer, the same every run.
DEFAULT_PROMPT = ("Write a detailed story about a lighthouse keeper who finds a message in a "
                  "bottle, and what she does next.")


@dataclasses.dataclass(frozen=True)
class Slo:
    """The most a request's TTFT and TPOT may be, in milliseconds; None sets no bound."""

    ttft_ms: Optional[float] = None
    tpot_ms: Optional[float] = None

    def given(self) -> bool:
        """Whether any bound was set: goodput is reported only then."""
        return self.ttft_ms is not None or self.tpot_ms is not None

    def met(self, timing: "RequestTiming") -> bool:
        """Whether ``timing`` succeeded within every bound set. A reply of one token has no
        TPOT, so it cannot miss that bound; a reply of none misses a TTFT bound."""
        if not timing.ok:
            return False
        if self.ttft_ms is not None and (timing.ttft is None
                                         or timing.ttft * 1000 > self.ttft_ms):
            return False
        return not (self.tpot_ms is not None and timing.tpot is not None
                    and timing.tpot * 1000 > self.tpot_ms)

    def to_json(self) -> dict:
        return {"ttft_ms": self.ttft_ms, "tpot_ms": self.tpot_ms}


@dataclasses.dataclass(frozen=True)
class BenchPlan:
    """One run: ``concurrency`` clients in a closed loop, for ``requests`` requests or for
    ``duration_s`` seconds (exactly one of them), after ``warmup`` requests not measured."""

    url: str
    model: str
    mode: str = ""
    concurrency: int = 4
    requests: Optional[int] = 32
    duration_s: Optional[float] = None
    warmup: int = 1
    prompt: str = DEFAULT_PROMPT
    max_tokens: int = 128
    ignore_eos: bool = False
    timeout_s: float = 600.0
    slo: Slo = Slo()
    per_request: bool = False
    #: Characters of a system prompt shared by each group of requests; 0 sends ``prompt``
    #: alone (:class:`~omnia_infer.bootstrap.commands.tools.bench.load.workload.Workload`).
    shared_prefix: int = 0
    #: How many different shared prompts the requests are spread over.
    prefix_groups: int = 1
    #: Multi-turn chats: request ``n`` is a turn of conversation ``n % conversations``, which
    #: grows by one turn (``turn_chars`` of user text and a reply) each time it comes round,
    #: over ``turns`` turns, then starts again; 0: single requests.
    conversations: int = 0
    turns: int = 8
    turn_chars: int = 600

    def __post_init__(self) -> None:
        """Raises ValueError naming the first thing that cannot be run."""
        problems = [
            (not self.url.startswith(("http://", "https://")),
             f"the url starts with http:// or https://, not {self.url!r}"),
            (not self.model, "a model is needed"),
            (self.mode not in ("", "cpu", "gpu"), f"the mode is cpu or gpu, not {self.mode!r}"),
            (self.concurrency < 1, "the concurrency is 1 or more"),
            ((self.requests is None) == (self.duration_s is None),
             "give a number of requests or a duration, not both"),
            (self.requests is not None and self.requests < 1, "the requests are 1 or more"),
            (self.duration_s is not None and self.duration_s <= 0, "the duration is above 0"),
            (self.warmup < 0, "the warmup is 0 or more"),
            (not self.prompt, "the prompt is not empty"),
            (self.max_tokens < 1, "max tokens is 1 or more"),
            (self.timeout_s <= 0, "the timeout is above 0"),
            (any(v is not None and v <= 0 for v in (self.slo.ttft_ms, self.slo.tpot_ms)),
             "an SLO is above 0 ms"),
            (self.shared_prefix < 0, "the shared prefix is 0 characters or more"),
            (self.prefix_groups < 1, "the prefix groups are 1 or more"),
            (self.prefix_groups > 1 and self.shared_prefix == 0,
             "prefix groups need a shared prefix"),
            (self.conversations < 0, "the conversations are 0 or more"),
            (self.turns < 1, "the turns are 1 or more"),
            (self.turn_chars < 1, "the turn characters are 1 or more"),
        ]
        for wrong, said in problems:
            if wrong:
                raise ValueError(said)

    def body(self) -> bytes:
        """The chat request every measured request sends: streamed, with its usage, greedy."""
        body = {"model": self.model, "messages": [{"role": "user", "content": self.prompt}],
                "max_tokens": self.max_tokens, "stream": True,
                "stream_options": {"include_usage": True}, "temperature": 0}
        if self.ignore_eos:
            body["ignore_eos"] = True
        return json.dumps(body, sort_keys=True).encode()

    def describe(self) -> dict:
        """What the run was asked to do, for its ``bench_start`` line (never the key)."""
        return {"url": self.url, "model": self.model, "mode": self.mode,
                "concurrency": self.concurrency, "requests": self.requests,
                "duration_s": self.duration_s, "warmup": self.warmup,
                "max_tokens": self.max_tokens, "ignore_eos": self.ignore_eos,
                "timeout_s": self.timeout_s, "prompt_chars": len(self.prompt),
                "shared_prefix": self.shared_prefix, "prefix_groups": self.prefix_groups,
                "slo": self.slo.to_json(),
                **({"conversations": self.conversations, "turns": self.turns,
                    "turn_chars": self.turn_chars} if self.conversations else {})}
