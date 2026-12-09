"""What each request of a run sends: the plan's own body, or, with a shared prefix, a long
system prompt from one of a few groups ahead of a user message of its own, to measure
cache-aware routing (``bench --shared-prefix CHARS --prefix-groups N``).

The groups are drawn in a fixed pseudo-random order (the same in every run), never in turn:
groups taken in turn would line up with a round-robin router and flatter it.
"""

from __future__ import annotations

import json
import random
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from omnia_infer.inference.bench.plan import BenchPlan


class Workload:
    """Without a shared prefix: exactly ``plan.body()``. With one: a system message of at
    least ``shared_prefix`` characters of word text, one per group (seeded by the group, and
    starting with its number, so groups differ from their first chunk), then the user message
    ``f"{plan.prompt} [{n}]"``."""

    WORDS: ClassVar[tuple[str, ...]] = (
        "anchor", "harbor", "signal", "lantern", "compass", "current", "beacon", "voyage",
        "island", "shore", "tide", "storm", "keeper", "rope", "sail", "mast",
        "chart", "north", "river", "valley", "summit", "forest", "meadow", "stone",
        "bridge", "garden", "window", "letter", "bottle", "message", "answer", "question",
        "morning", "evening", "winter", "summer", "silver", "copper", "amber", "violet",
        "careful", "quiet", "steady", "bright", "distant", "hidden", "ancient", "gentle",
        "travel", "listen", "gather", "follow", "measure", "notice", "remember", "return",
        "paper", "candle", "engine", "lighthouse", "record", "station", "harvest", "journey",
    )

    def __init__(self, plan: "BenchPlan") -> None:
        self._plan = plan
        self._plain = plan.body()
        self._prefixes = tuple(self._prefix(group) for group in range(plan.prefix_groups)) \
            if plan.shared_prefix else ()

    def group(self, n: int) -> int:
        """The group request ``n`` draws: the same in every run."""
        return random.Random(n).randrange(self._plan.prefix_groups)

    def body(self, n: int) -> bytes:
        """What request ``n`` sends (the warmup's are numbered below 0)."""
        if not self._prefixes:
            return self._plain
        payload = json.loads(self._plain)
        payload["messages"] = [{"role": "system", "content": self._prefixes[self.group(n)]},
                               {"role": "user", "content": f"{self._plan.prompt} [{n}]"}]
        return json.dumps(payload, sort_keys=True).encode()

    def _prefix(self, group: int) -> str:
        rng = random.Random(f"omnia-infer-bench-prefix-{group}")
        words = [f"Group {group}."]
        length = len(words[0])
        while length < self._plan.shared_prefix:
            word = rng.choice(self.WORDS)
            words.append(word)
            length += len(word) + 1
        return " ".join(words)
