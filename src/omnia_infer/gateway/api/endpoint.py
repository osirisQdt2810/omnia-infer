"""``Endpoint``: a public path that reaches a model, said once, in the file of its route: which kind
answers it, and what a token must allow."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omnia_infer.core.home.tokens import Permission


@dataclasses.dataclass(frozen=True)
class Endpoint:
    #: The kind of model that answers.
    kind: str
    path: str
    #: What a caller's token must allow.
    permission: "Permission"
    #: ``WEBSOCKET`` for a live stream.
    method: str = "POST"
    #: Whether its replies say how many tokens they used.
    counts_tokens: bool = False
