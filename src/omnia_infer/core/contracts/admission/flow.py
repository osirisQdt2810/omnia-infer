"""``Flow``: who a request is for, as fair admission weighs it (D23)."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class Flow:
    """Who a request is for: its tenant, its weight and its priority class (0 first)."""

    tenant: str
    weight: float = 1.0
    rank: int = 1
