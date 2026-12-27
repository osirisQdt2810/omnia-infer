"""What each request of a run sends: the plan's own body, or, with a shared prefix, a long
system prompt from one of a few groups ahead of a user message of its own, to measure
cache-aware routing (``bench --shared-prefix CHARS --prefix-groups N``); or, with conversations,
one turn of a multi-turn chat that grows turn by turn (``bench --conversations N --turns T
--turn-chars C``), the history a cache-aware router should find where it left it.

The groups are drawn in a fixed pseudo-random order (the same in every run), never in turn:
groups taken in turn would line up with a round-robin router and flatter it.
"""

from __future__ import annotations

import json
import random
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from omnia_infer.bootstrap.commands.tools.bench.plan import BenchPlan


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
        if self._plan.conversations:
            return self._turn(n)
        if not self._prefixes:
            return self._plain
        payload = json.loads(self._plain)
        payload["messages"] = [{"role": "system", "content": self._prefixes[self.group(n)]},
                               {"role": "user", "content": f"{self._plan.prompt} [{n}]"}]
        return json.dumps(payload, sort_keys=True).encode()

    def _turn(self, n: int) -> bytes:
        """Turn ``t`` of conversation ``c``: its system prompt (its group's shared one, else
        its own), every earlier turn's user text and reply, then this turn's user text. The
        same ``(c, t)`` is the same body in every run; its earlier turns are a prefix of it."""
        plan = self._plan
        n -= 1  # the runner numbers its measured requests from 1: conversation 0 starts there
        conversation = n % plan.conversations
        turn = (n // plan.conversations) % plan.turns
        system = (self._prefixes[random.Random(f"conversation-{conversation}").randrange(
            plan.prefix_groups)] if self._prefixes else f"Conversation {conversation}.")
        messages = [{"role": "system", "content": system}]
        for earlier in range(turn):
            messages.append({"role": "user", "content": self._text(conversation, earlier, "q")})
            messages.append({"role": "assistant",
                             "content": self._text(conversation, earlier, "a")})
        messages.append({"role": "user", "content": self._text(conversation, turn, "q")})
        payload = json.loads(self._plain)
        payload["messages"] = messages
        return json.dumps(payload, sort_keys=True).encode()

    def _text(self, conversation: int, turn: int, side: str) -> str:
        """``turn_chars`` characters of word text, the same for the same turn in every run."""
        rng = random.Random(f"omnia-infer-bench-turn-{conversation}-{turn}-{side}")
        words = [f"Turn {turn}."]
        length = len(words[0])
        while length < self._plan.turn_chars:
            word = rng.choice(self.WORDS)
            words.append(word)
            length += len(word) + 1
        return " ".join(words)

    def _prefix(self, group: int) -> str:
        rng = random.Random(f"omnia-infer-bench-prefix-{group}")
        words = [f"Group {group}."]
        length = len(words[0])
        while length < self._plan.shared_prefix:
            word = rng.choice(self.WORDS)
            words.append(word)
            length += len(word) + 1
        return " ".join(words)
