"""``RequestMeter``, ``MeterSource``: what the gateway records of one request against its model. The
coordinator's per-model meter has these methods and more; a gateway worker process has its own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef


class RequestMeter(Protocol):
    """One model's meter, as the gateway's side writes to it."""

    def cached_tokens(self, predicted: int, reported: int, prompt: int) -> None:
        """One request's cached prompt tokens, as the router predicted them and as the engine
        reported them, and its prompt tokens."""


class MeterSource(Protocol):
    def for_ref(self, ref: "ModelRef") -> RequestMeter:
        """``ref``'s meter."""
