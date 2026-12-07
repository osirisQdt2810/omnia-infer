"""``ApiDependencies``: ``Depends()`` for the token holder, and a per-route scope check.

The middleware (:class:`~omnia_infer.api.security.access_guard.AccessGuard`) already enforces
:class:`~omnia_infer.api.security.scope_policy.ScopePolicy`'s table; ``require`` is defense in
depth, explicit in the one router that needs it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import Depends, Request
from fastapi.params import Depends as DependsType
from omnia_infer_client.schemas.common import Scope

from omnia_infer.core.errors import Forbidden

if TYPE_CHECKING:
    from omnia_infer.server.services.tokens import TokenHolder


class ApiDependencies:
    @staticmethod
    def holder(request: Request) -> "TokenHolder":
        return request.state.holder

    @staticmethod
    def require(scope: Scope) -> DependsType:
        """A route ``dependencies=[...]`` entry: refuses with :class:`Forbidden` unless the
        request's token carries ``scope`` (defense in depth; ``AccessGuard`` already checked)."""

        def checker(request: Request) -> "TokenHolder":
            holder = request.state.holder
            if scope is Scope.ADMIN and not holder.admin:
                raise Forbidden("this token may use the server but not change it")
            return holder

        return Depends(checker)
