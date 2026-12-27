"""``Account``: what a reply used, told to whoever wants to know (``Exchange.endings``): a tenant's
quota, and the cached prompt tokens a precise route predicted, counted beside those the engine
reports (D25). Read off a whole reply at once, off a stream by a tap as it is relayed; where nobody
asks, the reply is not read at all.

Holds: ``CachedTokens`` and ``Meters`` (what counts them, for one model and for every one) and
``Account``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Callable, Optional, Protocol

from omnia_infer.gateway.pipeline.exchange import Exchange, Forwarded, Onward
from omnia_infer.gateway.pipeline.forwarding.sender import ReplicaSender
from omnia_infer.gateway.quota.usage import Usage, UsageTap

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef


class CachedTokens(Protocol):
    def cached_tokens(self, predicted: int, reported: int, prompt: int) -> None:
        """One request's cached prompt tokens, as the router predicted them and as the engine
        reported them, and its prompt tokens."""


class Meters(Protocol):
    def for_ref(self, ref: "ModelRef") -> CachedTokens:
        """``ref``'s meter."""


class Account:
    def __init__(self, meters: Meters) -> None:
        self._meters = meters

    async def __call__(self, exchange: Exchange, onward: Onward) -> Forwarded:
        forwarded = await onward(exchange)
        call, context, endings = exchange.call, exchange.context, exchange.endings
        if call.counts_tokens and context is not None and context.prefix is not None:
            endings.append(self._paired(exchange.ref, context.prefix[0]))
        if not endings:
            return forwarded
        usage = None
        if call.counts_tokens:
            if ReplicaSender.streams(forwarded.response):
                return dataclasses.replace(forwarded, usage=UsageTap(len(call.body),
                                                                     ends=endings))
            usage = UsageTap.of_body(forwarded.response.content, len(call.body))
        for ending in endings:
            ending(usage)
        return forwarded

    def _paired(self, ref: "ModelRef", predicted: int) -> Callable[[Optional[Usage]], None]:
        """Counts ``predicted`` with what the engine reports, where it reports any."""
        def paired(usage: Optional[Usage]) -> None:
            if usage is not None and usage.cached_tokens is not None and not usage.estimated:
                self._meters.for_ref(ref).cached_tokens(predicted, usage.cached_tokens,
                                                        usage.prompt_tokens)

        return paired
