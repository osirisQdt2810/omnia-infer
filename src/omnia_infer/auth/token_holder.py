"""``TokenHolder``: who presented a token, and what it may do."""

from __future__ import annotations

import dataclasses

from omnia_infer_client.schemas.common import Scope


@dataclasses.dataclass(frozen=True)
class TokenHolder:
    name: str
    scopes: frozenset = dataclasses.field(default_factory=lambda: frozenset({Scope.USE}))

    @property
    def admin(self) -> bool:
        return Scope.ADMIN in self.scopes
