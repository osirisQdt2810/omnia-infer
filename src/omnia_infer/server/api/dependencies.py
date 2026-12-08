"""``ApiDependencies``: ``Depends()`` for the token holder, and a per-route scope check.

The middleware (:class:`~omnia_infer.server.api.policy.access.AccessGuard`) already enforces
:class:`~omnia_infer.server.api.policy.scopes.ScopePolicy`'s table; ``require`` is defense in
depth, explicit in the one router that needs it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fastapi import Depends, Header, Request
from fastapi.params import Depends as DependsType

from omnia_infer.client.schemas.values import MODE_HEADER, Scope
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

    @staticmethod
    def mode_header() -> DependsType:
        """A model route's ``dependencies=[...]`` entry that documents the ``X-Omnia-Mode``
        request header in the contract; reading it is the inference service's own
        (``ModelResolver``), so this does nothing with it."""

        def documented(mode: Optional[str] = Header(
                None, alias=MODE_HEADER,
                description="cpu or gpu: the mode to run the model in. Without it: the mode "
                            "it is loaded in now, else GPU where it is installed and viable, "
                            "else CPU. A mode it is not installed in is 404 "
                            "model_not_installed.")) -> None:
            return None

        return Depends(documented)
