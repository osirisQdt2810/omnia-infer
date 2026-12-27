"""``RouteDigest``: what the router reads of a request, as it travels from a gateway worker to the
coordinator (``omnia.gateway.v1``; ``RouteRequest.digest`` makes it and ``of_digest`` reads it)."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class RouteDigest:
    """What the router reads of a request (D21): its ``RouteRequest``, hashes as 16 hex
    digits."""

    chunks: tuple[str, ...] = ()
    session: str = ""
    blocks: tuple[str, ...] = ()
    block_tokens: int = 0
    prompt_tokens: int = 0
